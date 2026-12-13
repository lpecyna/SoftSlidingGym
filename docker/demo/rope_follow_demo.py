"""Headless RopeFollow rollout demo (no training).

Builds the SoftSlidingGym RopeFollow environment (NVIDIA FleX via PyFleX, EGL rendering),
generates fresh rope variations (random stiffness / friction / length), and rolls out
  * a random policy (as in examples/random_env.py), and
  * a simple scripted "tactile-following" P-controller that slides the gripper along the rope
    using the key_point observation [Y, theta, picker xyz, grasp, vision(4)],
reporting the environment's own per-episode metrics (farthest, stay_last10, end type).
"""
import argparse
import json
import os
import os.path as osp
import time

import numpy as np

from softgym.registered_env import env_arg_dict, SOFTGYM_ENVS
from softgym.utils.normalized_env import normalize
from softgym.utils.visualization import save_numpy_as_gif


def outcome(info):
    if info.get('get_end_stay'):
        return 'hold_the_end'
    if info.get('get_end_fall'):
        return 'reach_end_but_drop'
    if info.get('stop_before'):
        return 'stop_before'
    return 'drop_before'


def scripted_action(obs):
    """Hand-written baseline (not learned). obs = [Y, th, px, py, pz, grasp, is_out, out_pos, ang_conf, ang];
    normalized action [dx, dz, grasp] in [-1, 1] (raw: +-0.0025 per sub-step, grasp in [0, 1])."""
    Y, is_out = obs[0], obs[6]
    if is_out < 0.5:                         # no rope leaving the fingers: the free end is inside the grasp
        return np.array([0.0, 0.0, 0.6], dtype=np.float32)   # stop and squeeze (raw grasp 0.8)
    dx = 0.3                                 # slide forward along the rope (+x), raw 0.00075 per sub-step
    dz = np.clip(5.0 * Y, -1, 1)             # small lateral correction from the tactile contact line offset Y
    grasp = 0.5                              # raw grasp 0.75 (> 0.5 = pick, inverse mass 4.5 - 5*g)
    return np.array([dx, dz, grasp], dtype=np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--episodes', type=int, default=4)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--img_size', type=int, default=256)
    p.add_argument('--out', type=str, default='/out')
    p.add_argument('--grasp', type=float, default=None, help='override scripted normalized grasp')
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    np.random.seed(args.seed)

    env_kwargs = dict(env_arg_dict['RopeFollow'])
    env_kwargs.update(use_cached_states=False, save_cached_states=False,
                      num_variations=args.episodes, render=True, headless=True)
    t0 = time.time()
    env = normalize(SOFTGYM_ENVS['RopeFollow'](**env_kwargs))
    print('[demo] env created + %d variations generated in %.1f s' % (args.episodes, time.time() - t0))
    print('[demo] observation_space', env.observation_space.shape, 'action_space', env.action_space.shape,
          'raw action bounds', env._wrapped_env.action_space.low, env._wrapped_env.action_space.high,
          'horizon', env.horizon, 'action_repeat', env.action_repeat)

    results = []
    ok = True
    for policy in ('random', 'scripted'):
        for ep in range(args.episodes):
            t1 = time.time()
            obs = env.reset(config_id=ep)
            cfg = env.get_current_config()
            frames = [env.get_image(args.img_size, args.img_size)]
            ret, steps, info = 0.0, 0, {}
            finite = np.all(np.isfinite(obs))
            for t in range(env.horizon):
                if policy == 'random':
                    a = env.action_space.sample()
                else:
                    a = scripted_action(obs)
                    if args.grasp is not None:
                        a[2] = args.grasp
                obs, r, done, info = env.step(a)
                finite = finite and np.all(np.isfinite(obs)) and np.isfinite(r)
                ret += r
                steps += 1
                if t % 3 == 0:
                    frames.append(env.get_image(args.img_size, args.img_size))
                if done:
                    break
            frames.append(env.get_image(args.img_size, args.img_size))
            frames = np.array(frames)
            gif = osp.join(args.out, 'RopeFollow_%s_ep%d.gif' % (policy, ep))
            save_numpy_as_gif(frames, gif, fps=10)
            res = dict(policy=policy, episode=ep, segments=int(cfg['segment']),
                       friction=round(float(cfg['friction']), 3),
                       stretch=round(float(cfg['stretchstiffness']), 3),
                       bend=round(float(cfg['bendingstiffness']), 3),
                       steps=steps, ret=round(float(ret), 3),
                       farthest=int(round(float(info.get('farthest', np.nan)))),
                       stay_last10=int(info.get('stay_last10', 0)),
                       outcome=outcome(info), obs_finite=bool(finite),
                       frame_std=round(float(frames.std()), 2),
                       final_picker_x=round(float(obs[2]), 4),
                       seconds=round(time.time() - t1, 1))
            results.append(res)
            print('[demo] ' + json.dumps(res))
            if not finite or frames.std() < 1.0 or steps == 0:
                ok = False

    with open(osp.join(args.out, 'results.json'), 'w') as f:
        json.dump(results, f, indent=1)
    import imageio
    imageio.imwrite(osp.join(args.out, 'RopeFollow_initial.png'), env.get_image(512, 512))
    sc = [r for r in results if r['policy'] == 'scripted']
    rd = [r for r in results if r['policy'] == 'random']
    for name, rs in (('random', rd), ('scripted', sc)):
        print('[demo] summary %-8s: mean steps %.1f, mean progress %.0f%% of rope, outcomes %s'
              % (name, np.mean([r['steps'] for r in rs]),
                 100 * np.mean([(r['farthest'] + r['segments']) / r['segments'] for r in rs]),
                 [r['outcome'] for r in rs]))
    print('[demo] outputs in %s' % args.out)
    print('[demo] RESULT: %s' % ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
