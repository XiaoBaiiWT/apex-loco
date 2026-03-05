import isaacgym
import torch
import os
from legged_gym.envs import *
from legged_gym.utils import get_args, task_registry
from rsl_rl.modules.adaptation_module import AdaptationModule

def deploy(args):
    env, env_cfg = task_registry.make_env(name=args.task, args=args)
    runner, train_cfg = task_registry.make_alg_runner(env=env, name=args.task, args=args)
    resume_path = os.path.join(args.load_run, "model_{}.pt".format(args.checkpoint))
    runner.load(resume_path)
    actor_critic = runner.alg.actor_critic
    actor_critic.eval()

    # load adaptation module
    obs_dim = 42
    history_len = 50
    latent_dim = 8
    adaptation_module = AdaptationModule(obs_dim, history_len, latent_dim).to(env.device)
    adapt_path = os.path.join(args.load_run, "adaptation_module.pt")
    adaptation_module.load_state_dict(torch.load(adapt_path))
    adaptation_module.eval()

    obs_history = torch.zeros(env.num_envs, history_len, obs_dim, device=env.device)

    print("Starting deployment with adaptation module...")
    z_errors = []

    with torch.no_grad():
        for step in range(1000):
            obs = env.get_observations()
            privileged_obs = env.get_privileged_observations()

            # update history
            prop_obs = obs[:, :obs_dim]
            obs_history = torch.roll(obs_history, -1, dims=1)
            obs_history[:, -1, :] = prop_obs

            # predict z from history (deployment mode)
            z_hat = adaptation_module(obs_history)

            # ground truth z for comparison
            friction = privileged_obs[:, 235:]
            z = actor_critic.env_encoder(friction)

            # log error
            error = torch.nn.functional.mse_loss(z_hat, z).item()
            z_errors.append(error)

            # act using z_hat instead of encoder
            actor_input = torch.cat([obs, z_hat], dim=-1)
            actions = actor_critic.actor(actor_input)
            obs, privileged_obs, rewards, dones, infos = env.step(actions)

            if step % 100 == 0:
                print("Step {}/1000 | z_hat vs z MSE: {:.6f} | mean_reward: {:.4f}".format(
                    step, error, rewards.mean().item()))

    print("Mean z error over deployment: {:.6f}".format(sum(z_errors)/len(z_errors)))
    print("Deployment complete.")

if __name__ == "__main__":
    args = get_args()
    deploy(args)
