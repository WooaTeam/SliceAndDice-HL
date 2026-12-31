"""Five-view RGB-D optimization and contact refinement."""

from support import *


def guard_fit_inputs():
    """Catch accidental references to wearable outputs and evaluation labels during fitting."""
    banned = {
        "tests",
        "release",
        "wearable",
        "wearable_core",
        "audit_x6",
        "audit_landmarks",
        "audit_dynamic",
        "triad_decisions",
    }

    def check(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        p = Path(os.path.abspath(os.fsdecode(args[0])))
        if p.is_relative_to(D):
            parts = p.relative_to(D).parts
            if parts and (parts[0] in banned or any(Path(part).stem in tracks for part in parts)):
                raise RuntimeError(
                    "Reference view or evaluation label requested while fitting fruit poses at " + str(p)
                )

    sys.addaudithook(check)


def reconstruct(s, jobs=12, loops=3, refine_contacts=True):
    guard_fit_inputs()
    out = RECONSTRUCTION
    q = Timeline(container_scene(s))
    q.surface_guard = True
    assert q.views == gem
    validate_masks(q, q.views, True)
    base = out + "_core"
    optimize(q, base, jobs, loops)
    start = constraints.summary(q)
    fp = fingerprint(q)
    steps = 11 if q.z.get("physical_motion") else 7
    info = relax(q, steps=steps, wearable=False, verbose=True)
    if refine_contacts:
        # A stack of fragments may still overlap after the usual pass. Bound
        # the extra projection work and retain only an improved feasible state.
        for _ in range(2):
            before = info["result"]
            if before["time_with_overlap3"] <= 1 and before["max_intrusion"] <= 4.0:
                break
            prev = q.T.copy()
            extra = relax(q, steps=10, wearable=False, verbose=True)
            after = extra["result"]
            if (
                after["max_intrusion"] >= before["max_intrusion"]
                or after["time_with_overlap3"] > before["time_with_overlap3"]
                or after["floor_below_4"] > before["floor_below_4"]
            ):
                q.T[:] = prev
                break
            info.setdefault("first_result", before)
            info.setdefault("refinements", []).append(extra)
            info["result"] = after
    q.save(out, iteration=loops)
    print("final", s, info, flush=True)
    dump(
        D / out / s / "support.json",
        dict(parent=base, input_hash=fp, pose_hash=fingerprint(q), start=start, info=info),
    )
    verification(q, q.views, out, jobs)
    return q


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("clips", nargs="+", choices=list(IDs))
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--refine-contacts", action="store_true")
    a = p.parse_args()
    for s in a.clips:
        reconstruct(s, jobs=a.jobs, refine_contacts=a.refine_contacts)
