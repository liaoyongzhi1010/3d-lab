"""Frozen two-cup probes. The input and seed stay paired with pilot-v1."""
from suite import jobs, record, synth, load_pipe, seed_all, torch
import sys

CUPS = {'evaluation': 'Room_Essentials_Mug_White_Yellow',
        'validation': 'Cole_Hardware_Mug_Classic_Blue'}


def probes(arms):
    for seed in [2026, 123, 42]:
        for split, name in CUPS.items():
            for a in jobs(split, arms):
                if a.out.name == name and a.seed == seed:
                    yield a


@torch.inference_mode()
def early(a):
    pipe = load_pipe(True)
    count = [0]
    # Start with the weak-depth setting and decay during the latter steps.
    def schedule(net, inputs):
        t = count[0] / (a.steps - 1)
        net.conditioning_scale = a.scale * max(0., min(1., (0.8 - t) / .4))
        count[0] += 1
    hook = pipe.unet.register_forward_pre_hook(schedule)
    try:
        result = synth(a)
        assert count[0] == a.steps, count
    finally:
        hook.remove()
    return dict(**result, control_calls=count[0], schedule='0.25 until 40%, linear to zero by 80%')


def run(stage, arms):
    for a in probes(arms):
        if stage == 'generate':
            if a.arm == 'early':
                a.scale = .25
                record(a, 'generate', early)
            elif a.arm == 'light':
                a.scale = .125
                record(a, 'generate', synth)
            else:
                raise ValueError(a.arm)
        elif stage == 'mesh':
            reconstruct(a)


def reconstruct(a):
    from pipeline import mesh
    from silhouettes import evaluate
    from score import score
    import time, json
    d = a.dest
    for _ in range(100):
        if (d/'generate.json').exists():
            break
        time.sleep(3)
    assert (d/'generate.json').exists(), d
    a.dest = d/'fusion48'
    a.dest.mkdir(exist_ok=True)
    if (a.dest/'scores.json').exists():
        return
    a.fusion, a.amp = 48, True
    target = a.dest/'views.png'
    if not target.exists():
        target.symlink_to('../views.png')
    record(a, 'mesh', mesh)
    stats = evaluate(a.dest, a.gt, 192)
    (a.dest/'silhouettes.json').write_text(json.dumps(stats, indent=2))
    score(a.dest)


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2:])
