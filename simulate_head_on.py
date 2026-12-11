"""学習済み GC モデルで、指定した歩行者の動きを生成する。"""

import argparse
import csv
import json
from pathlib import Path
import string
import torch
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from easydict import EasyDict

from models.autoencoder import AutoEncoder


# CONFIG_PATH = "configs/gc_paper_split.yaml"
# MODEL_PATH = (
#     "experiments/gc_paper_split/"
#     "2026-12-08-02-03-52run/chpt/Epoch 198.pkl"
# )
CONFIG_PATH = "configs/ucy.yaml"
MODEL_PATH = (
    "experiments/ucy/"
    "2026-12-01-00-43-33run/chpt/Epoch 160.pkl"
)
DEVICE = "cuda"
DT = 0.08  # 秒
HISTORY_LENGTH = 8
ARRIVAL_DISTANCE = 0.5  # m

# 1人につき1行追加・削除する。座標・速度は x, y の順。
# 既存の条件を初期値として保持する。
PEDESTRIANS = [
    {"position": [5.0, 5.0], "destination": [15.0, 5.0], "velocity": [1.0, 0.0]},
    {"position": [15.0, 5.0], "destination": [5.0, 5.0], "velocity": [-1.0, 0.0]},
]


def run_one(args):
    parser = argparse.ArgumentParser()
    if args.scenario:
        with open(args.scenario, "r", encoding="utf-8") as file:
            pedestrians = json.load(file)
    else:
        pedestrians = PEDESTRIANS
    if not isinstance(pedestrians, list) or not pedestrians:
        parser.error("歩行者は1人以上のリストで指定してください")
    try:
        position = torch.tensor([p["position"] for p in pedestrians], dtype=torch.float32, device=DEVICE)
        destination = torch.tensor([p["destination"] for p in pedestrians], dtype=torch.float32, device=DEVICE)
        velocity = torch.tensor([p["velocity"] for p in pedestrians], dtype=torch.float32, device=DEVICE)
    except (KeyError, TypeError, ValueError) as exc:
        parser.error("各歩行者に position, destination, velocity を指定してください: {}".format(exc))
    num_people = len(pedestrians)
    if any(t.shape != (num_people, 2) or not torch.isfinite(t).all().item()
           for t in (position, destination, velocity)):
        parser.error("位置・目的地・速度はそれぞれ有限な [x, y] で指定してください")
    labels = [string.ascii_uppercase[i] if i < 26 else "P{}".format(i + 1)
              for i in range(num_people)]
    # 1. 学習時の設定と学習済みモデルを読み込む。
    with open(CONFIG_PATH, "r") as file:
        config = EasyDict(yaml.safe_load(file))

    model = AutoEncoder(config, encoder=None).to(DEVICE)
    weights = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(weights)
    model.eval()

    # 2. 各人の希望速度を初速度の大きさとする。
    acceleration = torch.zeros_like(position)
    desired_speed = torch.linalg.norm(velocity, dim=-1, keepdim=True)
    # 到着による停止処理の前に、指定した初期条件を保存する。
    initial_position = position.clone()
    initial_acceleration = acceleration.clone()

    # GC モデルは障害物入力を使う。遠くの5点を用い、距離のマスクで除外する。
    obstacles = torch.tensor([
        [-10000.0, 10000.0], [-10001.0, 10000.0],
        [-10002.0, 10000.0], [-10003.0, 10000.0],
        [-10004.0, 10000.0],
    ], device=DEVICE)

    # 3. 過去8フレームは初速度で直進していたと仮定する。
    history_frames = []
    for frames_ago in range(HISTORY_LENGTH - 1, -1, -1):
        past_position = position - velocity * DT * frames_ago
        state = torch.cat((past_position, velocity, acceleration), dim=-1)
        history_frames.append(state)
    history = torch.stack(history_frames, dim=1)  # [歩行者, 履歴, 状態]
    positions = [position.clone()]
    arrived = torch.linalg.norm(position - destination, dim=-1) < ARRIVAL_DISTANCE
    arrival_steps = [-1] * num_people
    for person in range(num_people):
        if arrived[person].item():
            arrival_steps[person] = 0
    velocity[arrived] = 0
    acceleration[arrived] = 0
    velocities = [velocity.clone()]
    accelerations = [acceleration.clone()]
    arrival_history = [arrived.clone()]

    for step in range(args.max_steps):
        if arrived.all().item():
            break
        # 4. 現在の状況から、近隣歩行者・障害物・目的地の情報を求める。
        current_state = torch.cat((position, velocity, acceleration), dim=-1)
        (
            _pedestrian_features,
            _obstacle_features,
            destination_features,
            near_pedestrian_indices,
            pedestrian_mask,
            near_obstacle_indices,
            obstacle_mask,
        ) = model.get_relative_features(
            position.unsqueeze(0).clone(),
            velocity.unsqueeze(0).clone(),
            acceleration.unsqueeze(0).clone(),
            destination.unsqueeze(0),
            obstacles,
            config.topk_ped,
            config.sight_angle_ped,
            config.dist_threshold_ped,
            config.topk_obs,
            config.sight_angle_obs,
            config.dist_threshold_obs,
        )

        self_features = torch.cat(
            (destination_features[0], velocity, acceleration, desired_speed), dim=-1
        )
        current_batch = current_state.unsqueeze(0)
        context = (
            current_batch,
            pedestrian_mask,
            self_features.unsqueeze(0),
            near_pedestrian_indices,
            history.unsqueeze(0),
            obstacles.unsqueeze(0),
            near_obstacle_indices,
            obstacle_mask,
        )

        # 5. 次の加速度を生成し、現在の速度・加速度から位置と速度を更新する。
        with torch.no_grad():
            next_acceleration = model.diffusion.sample(context=context, curr=current_batch)
            # sample() は1人のとき squeeze() で人数の次元を除く。
            next_acceleration = next_acceleration.reshape_as(position)

        next_position = position + velocity * DT
        next_velocity = velocity + acceleration * DT
        # 到着済みの歩行者は位置を固定し、速度・加速度を0にする。
        next_position[arrived] = position[arrived]
        next_velocity[arrived] = 0
        next_acceleration[arrived] = 0
        newly_arrived = (~arrived) & (
            torch.linalg.norm(next_position - destination, dim=-1) < ARRIVAL_DISTANCE
        )
        for person in range(num_people):
            if newly_arrived[person].item():
                arrival_steps[person] = step + 1
        arrived = arrived | newly_arrived
        next_velocity[arrived] = 0
        next_acceleration[arrived] = 0
        position, velocity, acceleration = next_position, next_velocity, next_acceleration
        positions.append(position.clone())
        velocities.append(velocity.clone())
        accelerations.append(acceleration.clone())
        arrival_history.append(arrived.clone())

        # 6. 毎フレーム履歴を更新して、次の予測に使う。
        new_state = torch.cat((position, velocity, acceleration), dim=-1)
        history = torch.cat((history[:, 1:, :], new_state.unsqueeze(1)), dim=1)

    # 7. 保存した位置を CSV と画像にする。
    trajectory = torch.stack(positions).cpu().numpy()
    velocity_history = torch.stack(velocities).cpu().numpy()
    acceleration_history = torch.stack(accelerations).cpu().numpy()
    arrived_history = torch.stack(arrival_history).cpu().numpy()
    initial_positions = initial_position.cpu().numpy()
    initial_accelerations = initial_acceleration.cpu().numpy()
    destinations = destination.cpu().numpy()
    # 同じ時刻の各歩行者を1行に並べる。加速度は停止処理後の状態値。
    with open(args.output + ".csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        fields = ["initial_x_m", "initial_y_m", "destination_x_m", "destination_y_m",
                  "initial_ax_m_s2", "initial_ay_m_s2", "x_m", "y_m",
                  "vx_m_s", "vy_m_s", "ax_m_s2", "ay_m_s2", "arrived"]
        writer.writerow(["frame", "time_s"] +
                        [label + "_" + field for label in labels for field in fields])
        for frame in range(len(trajectory)):
            row = [frame, round(frame * DT, 6)]
            for person in range(num_people):
                row.extend([*initial_positions[person], *destinations[person],
                            *initial_accelerations[person], *trajectory[frame, person],
                            *velocity_history[frame, person], *acceleration_history[frame, person],
                            int(arrived_history[frame, person])])
            writer.writerow(row)
    plt.figure(figsize=(8, 5))
    colors = plt.get_cmap("tab20")([i % 20 for i in range(num_people)])
    for person, label in enumerate(labels):
        plt.plot(trajectory[:, person, 0], trajectory[:, person, 1],
                 color=colors[person], label="Pedestrian " + label)
    goal = destination.cpu().numpy()
    plt.scatter(goal[:, 0], goal[:, 1], marker="*", s=120, color="black", label="Destinations")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.title("Generated trajectories")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output + ".png")
    plt.close()

    # 8. 同じ位置列から GIF を作る。表示速度は 0.08 秒/フレーム。
    fig, ax = plt.subplots(figsize=(8, 5))
    for person in range(num_people):
        ax.plot(trajectory[:, person, 0], trajectory[:, person, 1], color=colors[person], alpha=0.25)
    ax.scatter(goal[:, 0], goal[:, 1], marker="*", s=120, color="black", label="Destinations")
    dots = [ax.plot([], [], "o", color=colors[i], label="Pedestrian " + labels[i])[0]
            for i in range(num_people)]
    ax.set_xlim(min(trajectory[:, :, 0].min(), goal[:, 0].min()) - 1,
                max(trajectory[:, :, 0].max(), goal[:, 0].max()) + 1)
    ax.set_ylim(min(trajectory[:, :, 1].min(), goal[:, 1].min()) - 1,
                max(trajectory[:, :, 1].max(), goal[:, 1].max()) + 1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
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

    print("学習済みモデルを読み込みました")
    print("予測された加速度:", acceleration)
    print("更新後の位置:", position)
    print("更新後の速度:", velocity)
    print("履歴の形状:", history.shape)
    print("保存した時点数:", len(positions))
    for person, frame in enumerate(arrival_steps):
        if frame >= 0:
            print("歩行者{}: {:.2f}秒で到着".format(labels[person], frame * DT))
        else:
            print("歩行者{}: {:.2f}秒以内に未到着".format(labels[person], args.max_steps * DT))
    print("保存しました: {}.csv, {}.png, {}.gif".format(args.output, args.output, args.output))
    return trajectory, destinations, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="head_on_results", help="保存先フォルダ名（既存の場合は番号を追加）")
    parser.add_argument("--scenario", help="歩行者の初期条件を記したJSONファイル")
    parser.add_argument("--max-steps", type=int, default=250, help="最大更新回数（初期値250）")
    parser.add_argument("--samples", type=int, default=1, help="同じ初期条件から生成する回数（初期値1）")
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error("--max-steps は1以上にしてください")
    if args.samples < 1:
        parser.error("--samples は1以上にしてください")
    requested_dir = Path(args.output)
    output_dir = requested_dir
    number = 1
    while output_dir.exists():
        output_dir = requested_dir.with_name(requested_dir.name + "_{:03d}".format(number))
        number += 1
    output_dir.mkdir(parents=True)
    print("保存先フォルダ: {}".format(output_dir), flush=True)

    trajectories = []
    for sample in range(args.samples):
        args.output = str(output_dir / "trajectory_{:03d}".format(sample + 1))
        print("\n軌道 {}/{} を生成します".format(sample + 1, args.samples), flush=True)
        trajectory, destinations, labels = run_one(args)
        trajectories.append(trajectory)

    # 色は歩行者ごとに固定し、同じ歩行者の各回の軌道を重ねる。
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.get_cmap("tab20")([i % 20 for i in range(len(labels))])
    for sample, trajectory in enumerate(trajectories):
        for person, label in enumerate(labels):
            ax.plot(trajectory[:, person, 0], trajectory[:, person, 1],
                    color=colors[person], alpha=0.55,
                    label="Pedestrian " + label if sample == 0 else None)
    ax.scatter(destinations[:, 0], destinations[:, 1], marker="*", s=120,
               color="black", label="Destinations")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("All generated trajectories ({} samples)".format(args.samples))
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    combined_path = output_dir / "all_trajectories.png"
    fig.savefig(str(combined_path))
    plt.close(fig)
    print("全軌道を重ねた画像: {}".format(combined_path))


if __name__ == "__main__":
    main()
