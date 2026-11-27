"""Spatially targeted white-box PGD attack on the transmitted feature map.

The attack is the one of ROBOSAC (Li et al.): the malicious collaborator adds a perturbation to its L3 feature map
(after alignment to the ego frame, 256 x 32 x 32) and optimizes it with projected gradient descent against the
detector, whose parameters stay fixed. Following the original loop (``tools/det/robosac.py``):
- pseudo labels are the ego-only classification output thresholded at its mean; the loss is the focal loss of the
  *inverted* labels, i.e. the attacker pushes the classifier away from the ego-only decision;
- the perturbation starts from 0.1 * N(0, 1), takes 15 sign-gradient steps of size 0.1, and is clamped to
  [-0.5, 0.5] only inside the model's forward pass (``DetModelBase``), where it is added to the attacker's feature
  map after the warp;
- the perturbation is optimized against the complete team (all agents are fused) and the same perturbation is
  then used for every fusion in which the attacker takes part.

The only change is spatial: the loss is summed over the ego output locations inside a q x q target square instead of
over the whole output. The perturbation itself is not spatially restricted: it covers the whole feature map of the attacker, and
its effect outside the target is a result of the experiment, not a constraint.
"""
import numpy as np

EGO, CHANNELS, FUSED_SIZE, M_SIZE, ANCHORS = 1, 256, 32, 256, 6
# Delta of the paper, PGD step size, number of PGD steps, scale of the initial noise. The authors' robosac.py calls the
# first three eps, alpha, adv_iter (names kept in the stored files and in the detector API).
PERTURBATION_BOUND, STEP_SIZE, STEPS, INIT_SCALE = 0.5, 0.1, 15, 0.1
IDENTITY_TOLERANCE = 1e-6


def loss_mask_array(locations, n_agents, ego=EGO, anchors=ANCHORS):
    """float32 (n_agents, 256 * 256 * anchors, 1): ones only for the ego, only at the given output locations.

    The flat index (row * 256 + col) * 6 + anchor follows ``get_cls_loc_result`` of the detector.
    """
    mask = np.zeros((n_agents, M_SIZE * M_SIZE * anchors, 1), dtype=np.float32)
    mask[ego, :, 0] = np.repeat(np.asarray(locations, dtype=np.float32).reshape(-1), anchors)
    return mask


def full_loss_mask(n_agents, all_agents, ego=EGO, anchors=ANCHORS):
    """All-ones loss mask over every agent or over the ego only (used by the identity check)."""
    size = M_SIZE * M_SIZE * anchors
    if all_agents:
        return np.ones((n_agents, size, 1), dtype=np.float32)
    mask = np.zeros((n_agents, size, 1), dtype=np.float32)
    mask[ego] = 1.
    return mask


def initial_perturbation(seed, scale=INIT_SCALE):
    """float32 (256, 32, 32): scaled standard normal noise drawn from ``seed``."""
    raw = np.random.default_rng(int(seed)).standard_normal((CHANNELS, FUSED_SIZE, FUSED_SIZE),
                                                           dtype=np.float32) * np.float32(scale)
    return raw.astype(np.float32)


# ---- torch part ----------------------------------------------------------------------------------------------

def pseudo_ground_truth(model, batch):
    """One-hot pseudo labels from the ego-only classification output (``robosac.py`` lines 594-600)."""
    import torch
    with torch.no_grad():
        cls = model(batch["bev"], batch["trans"], batch["num"], batch_size=1, pert=None,
                    no_fuse=True, ego_agent=EGO)["cls"]
        mean = torch.mean(cls, dim=2)
        cls[:, :, 0] = cls[:, :, 0] > mean
        cls[:, :, 1] = cls[:, :, 1] > mean
        return cls.clone().detach()


def inverted_labels(pseudo):
    """Inverted labels, as ``cls_loss_calculator`` (CoDetModule.py)."""
    return (~pseudo.bool()).float()


def attacker_perturbation(pert, attacker, n_agents):
    """(n_agents, 256, 32, 32): the perturbation on the attacker, zeros on every other agent."""
    import torch
    return torch.stack([pert if j == attacker else torch.zeros_like(pert) for j in range(n_agents)])


def target_loss(cls, inverted, loss_mask, criterion, n_agents):
    """sum(mask * focal loss) / n_agents: the original reduction restricted to the selected output locations."""
    import torch
    return torch.sum(loss_mask * criterion(cls, inverted)) / n_agents


def pgd(forward_cls, inverted, init, loss_mask, attacker, criterion, step_size=STEP_SIZE, steps=STEPS):
    """PGD loop of the authors with a spatial loss mask.

    ``iterates[k]`` is the perturbation after k steps (k = 0..steps); ``losses[k]`` is the loss of
    ``iterates[k]`` (k < steps). The update is the literal rule of ``robosac.py`` line 702, without projection;
    the clamp to +-Delta (``eps``) happens in the model's forward pass.
    """
    import torch
    n = int(inverted.shape[0])
    pert = init.detach().clone()
    iterates = [pert.clone()]
    losses = []
    with torch.enable_grad():
        for _ in range(steps):
            pert.requires_grad_(True)
            cls = forward_cls(attacker_perturbation(pert, attacker, n))
            loss = target_loss(cls, inverted, loss_mask, criterion, n)
            grad, = torch.autograd.grad(loss, pert)
            losses.append(float(loss.item()))
            pert = (pert + step_size * grad.sign() * -1).detach()
            iterates.append(pert.clone())
    return dict(iterates=iterates, losses=losses)


def original_pgd_reference(model, config, batch, attacker, init_all, pseudo, bound=PERTURBATION_BOUND,
                           step_size=STEP_SIZE, steps=STEPS):
    """The authors' PGD loop (``robosac.py`` lines 692-703) run through ``FaFModule.cls_step``."""
    import torch
    import torch.optim as optim
    from coperception.utils.CoDetModule import FaFModule
    from coperception.utils.loss import SoftmaxFocalClassificationLoss, WeightedSmoothL1LocalizationLoss
    device = batch["bev"].device
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = {"cls": SoftmaxFocalClassificationLoss(), "loc": WeightedSmoothL1LocalizationLoss()}
    faf = FaFModule(model, model, config, optimizer, criterion, 0)
    data = {"bev_seq": batch["bev"], "labels": pseudo, "reg_targets": None, "reg_loss_mask": None,
            "anchors": batch.get("anchors"), "trans_matrices": batch["trans"], "num_agent": batch["num"],
            "ego_agent": EGO, "pert": None, "no_fuse": False, "collab_agent_list": None,
            "trial_agent_id": None, "confidence": None, "unadv_pert": None,
            "attacker_list": [attacker], "eps": bound}  # the authors' key
    pert = init_all.detach().clone().cpu()
    losses = []
    with torch.enable_grad():
        for _ in range(steps):
            pert.requires_grad = True
            data["pert"] = pert.to(device)
            losses.append(faf.cls_step(data, 1, ego_loss_only=False, ego_agent=EGO, invert_gt=True,
                                       self_result=pseudo, adv_method="pgd"))
            pert = pert + step_size * pert.grad.sign() * -1
            pert.detach_()
    return pert.detach().clone(), losses


def pgd_identity(model, config, batch, attacker, init, bound=PERTURBATION_BOUND, step_size=STEP_SIZE,
                 steps=STEPS):
    """Check that ``pgd`` with a full loss mask reproduces the authors' loop; returns a JSON-able dict.

    The gradient with respect to the perturbation flows only through the ego output; decoder and batch norm (eval)
    are per-sample independent, so the ego-only mask gives the same gradient as the original all-agent loss. The
    model parameters are frozen during the call (the reference runs an optimizer step) and restored afterwards.
    """
    import torch
    from coperception.utils.loss import SoftmaxFocalClassificationLoss
    n = int(batch["bev"].shape[0])
    device = batch["bev"].device
    flags = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)
    try:
        pseudo = pseudo_ground_truth(model, batch)
        inverted = inverted_labels(pseudo)
        init_t = torch.as_tensor(np.asarray(init, dtype=np.float32), device=device)
        init_all = torch.zeros((n, CHANNELS, FUSED_SIZE, FUSED_SIZE), device=device)
        init_all[attacker] = init_t
        ref_pert, ref_losses = original_pgd_reference(model, config, batch, attacker, init_all, pseudo,
                                                      bound, step_size, steps)
        criterion = SoftmaxFocalClassificationLoss()

        def forward_cls(p6):
            return model(batch["bev"], batch["trans"], batch["num"], batch_size=1, ego_agent=EGO,
                         pert=p6, attacker_list=[attacker], eps=bound)["cls"]

        runs = {}
        for name, everyone in (("all_agents", True), ("ego_only", False)):
            mask = torch.as_tensor(full_loss_mask(n, everyone), device=device)
            runs[name] = pgd(forward_cls, inverted, init_t, mask, attacker, criterion, step_size, steps)
    finally:
        for p, flag in zip(model.parameters(), flags):
            p.requires_grad_(flag)
    ref = ref_pert[attacker].cpu()
    diff_all = float((runs["all_agents"]["iterates"][-1].cpu() - ref).abs().max())
    diff_ego = float((runs["ego_only"]["iterates"][-1].cpu() - ref).abs().max())
    ref_l = np.asarray(ref_losses, dtype=np.float64)
    loss_diff = float(np.abs(np.asarray(runs["all_agents"]["losses"], dtype=np.float64) - ref_l).max())
    scale = max(1., float(np.abs(ref_l).max()))
    iterations_reference, iterations_here = len(ref_losses), len(runs["all_agents"]["losses"])
    tol = IDENTITY_TOLERANCE
    passed = bool(diff_all <= tol and diff_ego <= tol and loss_diff <= tol * scale
                  and iterations_reference == steps and iterations_here == steps)
    # gate JSON keys eps, alpha, adv_iter: the authors' names
    return dict(passed=passed, exact=bool(diff_all == 0. and diff_ego == 0.),
                max_abs_diff_all_agents=diff_all, max_abs_diff_ego_only=diff_ego,
                max_loss_abs_diff=loss_diff, iterations_reference=iterations_reference,
                iterations_here=iterations_here, eps=float(bound), alpha=float(step_size),
                adv_iter=int(steps), attacker=int(attacker), tolerance=tol)
