import isaacgym
import torch
import os
from legged_gym.envs import *
from legged_gym.utils import get_args, task_registry
from rsl_rl.modules.adaptation_module import AdaptationModule

def train_adaptation(args):
    env, env_cfg = task_registry.make_env(name=args.task, args=args)
    runner, train_cfg = task_registry.make_alg_runner(env=env, name=args.task, args=args)
    resume_path = os.path.join(args.load_run, "model_{}.pt".format(args.checkpoint))
    runner.load(resume_path)
    actor_critic = runner.alg.actor_critic
    actor_critic.eval()
    for param in actor_critic.parameters():
        param.requires_grad = False
    obs_dim = 42
    history_len = 50
    latent_dim = 8
    adaptation_module = AdaptationModule(obs_dim, history_len, latent_dim).to(env.device)
    optimizer = torch.optim.Adam(adaptation_module.parameters(), lr=1e-3)
    obs_history = torch.zeros(env.num_envs, history_len, obs_dim, device=env.device)
    print("Starting Phase 2 adaptation training...")
    num_iterations = 3000
    for iteration in range(num_iterations):
        with torch.no_grad():
            obs = env.get_observations()
            privileged_obs = env.get_privileged_observations()
            actor_obs = privileged_obs if privileged_obs is not None else obs
            prop_obs = obs[:, :obs_dim]
            obs_history = torch.roll(obs_history, -1, dims=1)
            obs_history[:, -1, :] = prop_obs
            actions = actor_critic.act_inference(actor_obs)
            obs, privileged_obs, rewards, dones, infos = env.step(actions)
            friction = privileged_obs[:, 235:]
            z = actor_critic.env_encoder(friction).detach()
        z_hat = adaptation_module(obs_history)
        loss = torch.nn.functional.mse_loss(z_hat, z)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if iteration % 500 == 0:
            print("Iteration {}/{} | Loss: {:.6f}".format(iteration, num_iterations, loss.item()))
    save_path = os.path.join(args.load_run, "adaptation_module.pt")
    torch.save(adaptation_module.state_dict(), save_path)
    print("Saved to {}".format(save_path))

if __name__ == "__main__":
    args = get_args()
    train_adaptation(args)
