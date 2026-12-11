"""SFM の目的地への力と歩行者同士の反発でシミュレーションする。"""

import argparse
import csv
import json
import string

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

DT = 0.08
TAU = 2.0  # GC の学習済みモデルと同じ目的地項の係数（秒）
ARRIVAL_DISTANCE = 0.5
# utils/utils.py の GC 向け v0 式 A*exp(-B*r) のパラメータ。
REPULSION_STRENGTH = 8.75
REPULSION_DECAY = 2.5

# 歩行者を1人ずつ追加・削除する。座標・速度は [x, y] の順。
# --scenario を指定した場合は、そちらのJSONの内容が優先される。
PEDESTRIANS = [
    {"position": [5.0, 4.0], "destination": [-5.0, 5.0], "velocity": [-1.0, 0.0]},
    {"position": [-5.0, 6.0], "destination": [5.0, 5.0], "velocity": [1.0, 0.0]},
]


def pedestrian_repulsion(position, strength, decay):
    """各歩行者から他の歩行者へ向かう反発加速度の合計を返す。"""
    # relative[i, j] は j から i に向かうベクトル。
    relative = position[:, None, :] - position[None, :, :]
    distance = np.linalg.norm(relative, axis=-1, keepdims=True)
    direction = np.divide(relative, distance, out=np.zeros_like(relative), where=distance > 0)
    forces = strength * np.exp(-decay * distance) * direction
    return forces.sum(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", help="歩行者の初期条件を記したJSONファイル")
    parser.add_argument("--output", default="sfm_goal", help="出力ファイルの接頭辞")
    parser.add_argument("--max-steps", type=int, default=250)
    parser.add_argument("--tau", type=float, default=TAU)
    parser.add_argument("--repulsion-strength", type=float, default=REPULSION_STRENGTH,
                        help="歩行者間の反発の強さ。0で無効")
    parser.add_argument("--repulsion-decay", type=float, default=REPULSION_DECAY,
                        help="距離による反発の減衰係数")
    args = parser.parse_args()
    if args.max_steps < 1 or not np.isfinite(args.tau) or args.tau <= 0:
        parser.error("max-steps は1以上、tau は正の有限数を指定してください")
    if (not np.isfinite(args.repulsion_strength) or args.repulsion_strength < 0 or
            not np.isfinite(args.repulsion_decay) or args.repulsion_decay < 0):
        parser.error("反発の強さと減衰係数は0以上の有限数を指定してください")
    if args.scenario:
        with open(args.scenario, encoding="utf-8") as file:
            pedestrians = json.load(file)
    else:
        pedestrians = PEDESTRIANS
    if not isinstance(pedestrians, list) or not pedestrians:
        parser.error("歩行者は1人以上のリストで指定してください")
    try:
        position = np.asarray([p["position"] for p in pedestrians], dtype=float)
        destination = np.asarray([p["destination"] for p in pedestrians], dtype=float)
        velocity = np.asarray([p["velocity"] for p in pedestrians], dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        parser.error("各歩行者に position, destination, velocity を指定してください: {}".format(exc))
    count = len(pedestrians)
    if any(a.shape != (count, 2) or not np.isfinite(a).all() for a in (position, destination, velocity)):
        parser.error("位置・目的地・速度はそれぞれ有限な [x, y] で指定してください")
    labels = [string.ascii_uppercase[i] if i < 26 else "P{}".format(i + 1) for i in range(count)]
    initial_position = position.copy()
    initial_acceleration = np.zeros_like(position)
    desired_speed = np.linalg.norm(velocity, axis=1, keepdims=True)
    acceleration = initial_acceleration.copy()
    arrived = np.linalg.norm(position - destination, axis=1) < ARRIVAL_DISTANCE
    arrival_steps = np.where(arrived, 0, -1)
    velocity[arrived] = 0
    positions, velocities, accelerations, arrivals = ([position.copy()], [velocity.copy()],
                                                       [acceleration.copy()], [arrived.copy()])

    for step in range(args.max_steps):
        if arrived.all():
            break
        delta = destination - position
        distance = np.linalg.norm(delta, axis=1, keepdims=True)
        direction = np.divide(delta, distance, out=np.zeros_like(delta), where=distance > 0)
        # 目的地へ向かう項と、歩行者同士の反発項を足す。
        goal_acceleration = (desired_speed * direction - velocity) / args.tau
        interaction_acceleration = pedestrian_repulsion(position, args.repulsion_strength, args.repulsion_decay)
        next_acceleration = goal_acceleration + interaction_acceleration
        # SPDiff のシミュレーションと同じ時間更新順序。
        next_position = position + velocity * DT
        next_velocity = velocity + acceleration * DT
        next_position[arrived] = position[arrived]
        newly_arrived = (~arrived) & (np.linalg.norm(next_position - destination, axis=1) < ARRIVAL_DISTANCE)
        arrival_steps[newly_arrived] = step + 1
        arrived |= newly_arrived
        next_velocity[arrived] = 0
        next_acceleration[arrived] = 0
        position, velocity, acceleration = next_position, next_velocity, next_acceleration
        positions.append(position.copy())
        velocities.append(velocity.copy())
        accelerations.append(acceleration.copy())
        arrivals.append(arrived.copy())

    trajectory = np.stack(positions)
    velocities = np.stack(velocities)
    accelerations = np.stack(accelerations)
    arrivals = np.stack(arrivals)
    fields = ["initial_x_m", "initial_y_m", "destination_x_m", "destination_y_m",
              "initial_ax_m_s2", "initial_ay_m_s2", "x_m", "y_m", "vx_m_s", "vy_m_s",
              "ax_m_s2", "ay_m_s2", "arrived"]
    with open(args.output + ".csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["frame", "time_s"] + [label + "_" + field for label in labels for field in fields])
        for frame in range(len(trajectory)):
            row = [frame, round(frame * DT, 6)]
            for person in range(count):
                row.extend([*initial_position[person], *destination[person], *initial_acceleration[person],
                            *trajectory[frame, person], *velocities[frame, person],
                            *accelerations[frame, person], int(arrivals[frame, person])])
            writer.writerow(row)

    colors = plt.get_cmap("tab20")([i % 20 for i in range(count)])
    fig, ax = plt.subplots(figsize=(8, 5))
    for person, label in enumerate(labels):
        ax.plot(trajectory[:, person, 0], trajectory[:, person, 1], color=colors[person], label="Pedestrian " + label)
    ax.scatter(destination[:, 0], destination[:, 1], marker="*", s=120, color="black", label="Destinations")
    ax.set(xlabel="x (m)", ylabel="y (m)", title="SFM trajectories")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output + ".png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for person in range(count):
        ax.plot(trajectory[:, person, 0], trajectory[:, person, 1], color=colors[person], alpha=0.25)
    ax.scatter(destination[:, 0], destination[:, 1], marker="*", s=120, color="black", label="Destinations")
    dots = [ax.plot([], [], "o", color=colors[i], label="Pedestrian " + labels[i])[0] for i in range(count)]
    ax.set_xlim(min(trajectory[:, :, 0].min(), destination[:, 0].min()) - 1,
                max(trajectory[:, :, 0].max(), destination[:, 0].max()) + 1)
    ax.set_ylim(min(trajectory[:, :, 1].min(), destination[:, 1].min()) - 1,
                max(trajectory[:, :, 1].max(), destination[:, 1].max()) + 1)
    ax.set_aspect("equal", adjustable="box")
    ax.set(xlabel="x (m)", ylabel="y (m)")
    ax.grid(True)
    ax.legend()

    def update(frame):
        for person, dot in enumerate(dots):
            dot.set_data([trajectory[frame, person, 0]], [trajectory[frame, person, 1]])
        ax.set_title("Time: {:.2f} s".format(frame * DT))
        return tuple(dots)

    animation = FuncAnimation(fig, update, frames=len(trajectory), interval=DT * 1000)
    animation.save(args.output + ".gif", writer=PillowWriter(fps=1 / DT))
    plt.close(fig)
    for person, frame in enumerate(arrival_steps):
        print("歩行者{}: {}".format(labels[person], "{:.2f}秒で到着".format(frame * DT)
                                 if frame >= 0 else "{:.2f}秒以内に未到着".format(args.max_steps * DT)))
    if count > 1:
        relative = trajectory[:, :, None, :] - trajectory[:, None, :, :]
        distances = np.linalg.norm(relative, axis=-1)
        pairs = np.triu_indices(count, k=1)
        pair_distances = distances[:, pairs[0], pairs[1]]
        print("歩行者間の最小距離: {:.3f} m".format(pair_distances.min()))
        print("0.5 m 未満のペア・フレーム数: {}".format(int(np.sum(pair_distances < 0.5))))
    print("保存しました: {}.csv, {}.png, {}.gif".format(args.output, args.output, args.output))


if __name__ == "__main__":
    main()
