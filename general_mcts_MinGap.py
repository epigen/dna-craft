"""
Generalized MCTS with MinGap Objective.

This can be used with any reward model (GOSAI, TRAP_CART Enformer, etc.)
by specifying the appropriate ON/OFF task indices. 
"""

import numpy as np
import torch
import torch.nn.functional as F
import random as rd
import pandas as pd

from diffusion_encode_update_CFG import Diffusion
import noise_schedule
import dataloader_encode_CFG
import random
import math

from tqdm import tqdm

# ─── Node ────────────────────────────────────────────────────────────────────

class Node:
    """
    Node class: partially unmasked DNA sequence in the MCTS tree.

    Attributes:
        config:       Hydra config object
        tokens:       dict with 'input_ids' (token tensor) and 'attention_mask'
        parentNode:   parent Node (None for root)
        childNodes:   list of child Node objects
        maxReward:    max reward vector (shape = 1)
        totalReward:  cumulative reward vector (shape = 1)
        visits:       number of times the node has been visited
        timestep:     diffusion timestep (0 = fully masked, num_steps = fully unmasked)
        sampleProb:   probability of sampling this node from the diffusion model
    """

    def __init__(
        self,
        config,
        tokens=None,
        parentNode=None,
        childNodes=None,
        scoreVector=None,
        maxReward=None,
        totalReward=None,
        timestep=None,
        sampleProb=None,
    ):
        self.config = config
        self.reward_config = getattr(self.config.mcts, "reward_config", "mean")
        self.parentNode = parentNode
        self.childNodes = childNodes if childNodes is not None else []
        self.scoreVector = scoreVector

        if maxReward is None:
            self.maxReward = np.zeros(1, dtype=np.float32)
        else:
            self.maxReward = maxReward

        if totalReward is None:
            self.totalReward = np.zeros(1, dtype=np.float32)
        else:
            self.totalReward = totalReward

        self.visits = 1
        self.timestep = timestep
        self.sampleProb = sampleProb
        self.tokens = tokens

    def selectNode(self):
        """Select child node with highest UCB-like score."""
        nodeStatus = self.getExpandStatus()

        if nodeStatus == 3:  # non-leaf node with children
            selected = max(self.childNodes, key=lambda c: np.mean(c.calcSelectScore()))
            return selected, selected.getExpandStatus()

        return self, nodeStatus

    def calcSelectScore(self):
        """UCB-like selection score: exploitation + exploration."""
        if self.reward_config == "max":
            reward = self.maxReward
        else:
            reward = self.totalReward / self.visits
            
        return reward + (
            self.config.mcts.sample_prob * np.sqrt(
                np.log(self.parentNode.visits) / self.visits
            )
        )
 
    def getExpandStatus(self):
        """
        Returns node status:
            1 = terminal (fully unmasked)
            2 = leaf (expandable)
            3 = non-leaf (already has children)
        """
        if self.timestep == self.config.sampling.steps:
            return 1
        elif self.timestep < self.config.sampling.steps and len(self.childNodes) == 0:
            return 2
        return 3

    def addChildNode(self, tokens, maxReward, totalReward, prob=None):
        """Add a child node at timestep + 1."""
        child = Node(
            config=self.config,
            tokens=tokens,
            parentNode=self,
            childNodes=[],
            maxReward=maxReward,
            totalReward=totalReward,
            timestep=self.timestep + 1,
            sampleProb=prob,
        )
        self.childNodes.append(child)
        return child

    def updateNode(self, max_rewards, total_rewards):
        """Backpropagation: accumulate rewards and increment visit count."""
        self.visits += 1
        self.maxReward = np.maximum(self.maxReward, max_rewards)
        self.totalReward += total_rewards


# ─── Generalized MCTS ───────────────────────────────────────────────────────

class MCTS:
    """
    Generalized MCTS for DNA sequence design with MinGap specificity objective.

    Args:
        config:               Hydra config object
        reward_model:         Any PyTorch model that takes one-hot DNA input and returns per-task scores
        score_function:       Optional AdvancedSpecificity instance for MinGap computation.
                              If provided, on/off_task_indices and aggfuncs are ignored.
        on_task_indices:      List of task indices to maximize (ON targets) — used only if score_function is None
        off_task_indices:     List of task indices to minimize (OFF targets) — used only if score_function is None
        on_aggfunc:           Aggregation for ON targets — used only if score_function is None
        off_aggfunc:          Aggregation for OFF targets — used only if score_function is None
        max_sequence_length:  Override for sequence length
        mdlm:                 Diffusion model
        target_class:         CFG conditioning class ID
        guidance_scale:       CFG gamma
    """

    def __init__(
        self,
        config,
        reward_model,
        score_function=None,
        on_task_indices=None,
        off_task_indices=None,
        on_aggfunc="mean",
        off_aggfunc="max",
        max_sequence_length=None,
        mdlm=None,
        target_class=None,
        guidance_scale=1.0,
        child_sampling_method="standard",
        lookahead_pool_size=512,
    ):
        self.config = config
        self.noise = noise_schedule.get_noise(config)
        self.time_conditioning = self.config.time_conditioning

        # Pareto front and sequence cache
        self.dnaParetoFront = {}
        self.oracle_call_counter = 0
        self.all_sequences = {}

        # Diffusion params
        self.num_steps = config.sampling.steps
        self.num_sequences = config.mcts.max_seqs
        self.guidance_scale = guidance_scale
        self.target_class = target_class
        self.mdlm = mdlm
        self.device = mdlm.device

        # Ensure target_class is a tensor on the correct device
        if self.target_class is not None:
            self.target_class = torch.tensor([self.target_class], device=self.device).long()

        if max_sequence_length is None:
            self.sequence_length = self.config.sampling.sequence_length
        else:
            self.sequence_length = max_sequence_length

        self.num_iter = config.mcts.num_iter
        self.num_child = config.mcts.num_children

        # Reward model (any oracle)
        self.reward_model = reward_model
        self.iter_num = 0

        # ── Specificity configuration ──
        self.score_function = score_function

        if score_function is not None:
            # Extract indices from the score_function for per-task tracking
            self.on_task_indices = list(score_function.on_transform.tasks)
            self.off_task_indices = list(score_function.off_transform.tasks)
        else:
            if on_task_indices is None or off_task_indices is None:
                raise ValueError(
                    "Either score_function or both on_task_indices and off_task_indices must be provided."
                )
            self.on_task_indices = on_task_indices
            self.off_task_indices = off_task_indices

        # Oracle indices whose predictions are stored (ON first, then OFF, no duplicates).
        self.relevant_task_indices = list(dict.fromkeys(
            int(i) for i in list(self.on_task_indices) + list(self.off_task_indices)
        ))

        # Per-task score tracking (relevant indices only)
        self.per_task_scores = {}  # task_index -> list of scores
        self.mingap_log = []

        # ── Lookahead tree pruning ──
        self.child_sampling_method = child_sampling_method
        self.lookahead_pool_size = lookahead_pool_size
        if self.child_sampling_method != "standard":
            print(f"Lookahead tree pruning enabled: method={self.child_sampling_method}, "
                  f"pool_size={self.lookahead_pool_size}, "
                  f"num_children={self.num_child}")

    def compute_specificity(self, raw_scores):
        """
        Compute LogSumExp specificity from raw oracle scores.
        Specificity = ON - LogSumExp(OFF)
        Then normalize to [0, 1] using Sigmoid for stable UCB search.
        
        Args:
            raw_scores: numpy array of shape (num_tasks,)
            
        Returns:
            raw_specificity, normalized_specificity
        """
        on_score = np.mean([raw_scores[i] for i in self.on_task_indices])

        if len(self.off_task_indices) == 0:
            # No off-targets: specificity is the mean target activity.
            raw_specificity = float(on_score)
        else:
            off_scores = np.array([raw_scores[i] for i in self.off_task_indices])

            # Numerically stable LogSumExp: logsumexp(x) = max(x) + log(sum(exp(x - max(x))))
            # Prevents underflow (exp → 0 → log(0) = -inf) and overflow (exp → inf)
            max_off = np.max(off_scores)
            smooth_max_off = max_off + np.log(np.sum(np.exp(off_scores - max_off)))
            raw_specificity = float(on_score - smooth_max_off)

        # Clamp sigmoid input to avoid overflow in exp(-x) for very negative specificity
        clamped = np.clip(raw_specificity, -50, 50)
        normalized_specificity = float(1 / (1 + np.exp(-clamped)))
        
        return raw_specificity, normalized_specificity

    def _select_scores(self, raw_scores):
        """Return {oracle_index: prediction} for relevant_task_indices only.

        The vector is flattened first, so (tasks,), (1, tasks), (tasks, 1) and a
        single-output oracle all work.
        """
        flat = np.asarray(raw_scores).reshape(-1)
        return {idx: flat[idx] for idx in self.relevant_task_indices}

    def updateParetoFront(self, sequence, raw_scores, mingap, tokens):
        """
        Removes sequences that are dominated by scoreVector.
        Adds the DNA sequence if it is non-dominated and its scoreVector.
        """
        paretoSize = len(self.dnaParetoFront)
        scoreVector = np.array([mingap], dtype=np.float32)
        selected_scores = self._select_scores(raw_scores)
                
        if paretoSize == 0:
            self.dnaParetoFront[sequence] = {
                'scores': selected_scores,
                'mingap': mingap,
                'token_ids': tokens
            }
            return np.ones(1, dtype=np.float32)

        nondominate = []
        delete = []
        rewardVector = np.zeros(1, dtype=np.float32)
        
        for k, v in self.dnaParetoFront.items():
            existing_mingap = v['mingap']
            nondominated = scoreVector >= np.array([existing_mingap])
            dominant = scoreVector > np.array([existing_mingap])
            rewardVector += nondominated[0]

            if nondominated.all() and dominant.any():
                delete.append(k)
                nondominate.append(True)
            elif nondominated.all():
                nondominate.append(True)
            else:
                nondominate.append(False) 
        
        nondominate = np.asarray(nondominate)
        if nondominate.all():
            self.dnaParetoFront[sequence] = {
                'scores': selected_scores,
                'mingap': mingap,
                'token_ids': tokens
            }
        
        while len(self.dnaParetoFront) > self.num_sequences:
            if delete:
                del self.dnaParetoFront[delete.pop(0)]
            else:
                min_seq = min(self.dnaParetoFront, key=lambda k: self.dnaParetoFront[k]['mingap'])
                del self.dnaParetoFront[min_seq]
        
        rewardVector /= max(paretoSize, 1)
        return rewardVector

    def rerank_diffusion_candidates(self, mingaps, sampling_logs):
        """
        Rank oversampled candidates by reward, policy, or hybrid score.

        Only normalizes (z-score) in hybrid mode to combine the two signals.
        In reward/policy mode, raw scores are used directly.

        Args:
            mingaps:       numpy array (pool_size,) — raw MinGap specificity
            sampling_logs: numpy array (pool_size,) — diffusion log-probabilities

        Returns:
            proposal_score, reward_component, policy_component  (all numpy, pool_size)
        """
        if self.child_sampling_method == "reward_guided":
            return mingaps, mingaps, sampling_logs
        elif self.child_sampling_method == "policy_guided":
            return sampling_logs, mingaps, sampling_logs
        elif self.child_sampling_method == "hybrid_guided":
            # Z-score normalize to combine signals on the same scale
            reward_norm = (mingaps - mingaps.mean()) / (mingaps.std() + 1e-8)
            policy_norm = (sampling_logs - sampling_logs.mean()) / (sampling_logs.std() + 1e-8)
            proposal_score = 0.5 * reward_norm + 0.5 * policy_norm
            return proposal_score, reward_norm, policy_norm
        else:
            return mingaps, mingaps, sampling_logs

    def reset(self):
        self.iter_num = 0
        self.all_sequences = {}
        self.oracle_call_counter = 0
        self.per_task_scores = {}
        self.mingap_log = []

    def forward(self, rootNode):
        """Run MCTS from rootNode for num_iter iterations."""
        self.reset()

        while self.iter_num < self.num_iter:
            self.iter_num += 1

            leafNode, nodeStatus = self.select(rootNode)

            if nodeStatus == 2:
                self.expand(leafNode)
            elif nodeStatus == 1:
                print(f"Reached terminal node at iteration {self.iter_num}")

        return self.all_sequences

    def select(self, currNode):
        """Traverse the tree from root to a leaf node."""
        while True:
            currNode, nodeStatus = currNode.selectNode()
            if nodeStatus != 3:
                return currNode, nodeStatus

    def _build_rollout_schedule(self, parentNode, eps=1e-5):
        """
        Timestep values for one expansion, shared by both expansion paths.

        Returns:
            dt_base: float — one denoising step of the full schedule
            t_start: float — the parent's own timestep, where its children are sampled from
        """
        dt_base = (1 - eps) / self.num_steps
        t_start = max(1.0 - parentNode.timestep * dt_base, eps)
        return dt_base, t_start

    def estimate_x0_sequences(self, x_children, child_timestep, eps):
        dt_base = (1 - eps) / self.num_steps
        t_scalar = 1.0 - child_timestep * dt_base
        t_child = torch.full(
            (x_children.shape[0], 1),
            t_scalar,
            device=self.device,
        )
        sigma_child, _ = self.noise(t_child)
        if sigma_child.ndim > 1:
            sigma_child = sigma_child.squeeze(-1)

        if self.target_class is not None:
            cond_batch = self.target_class.expand(x_children.shape[0])
        else:
            cond_batch = None

        if getattr(self.mdlm.config.guidance, "cfg", False) and cond_batch is not None:
            probs = self.mdlm._get_cfg_logits(
                x_children, sigma_child, cond=cond_batch, gamma=self.guidance_scale
            )
        else:
            probs = self.mdlm.forward(x_children, sigma_child).exp()

        x0_hat = probs[:, :, :4].argmax(dim=-1)
        return torch.where(x_children == self.mdlm.mask_index, x0_hat, x_children)

    def _rollout_and_score(self, x_children, parent_timestep, eps, batch_size):
        """
        Roll out candidates to completion using fast estimate_x0_sequences,
        and score with the oracle.

        Shared by both standard and lookahead expansion paths.

        Returns:
            x_rollout: Tensor (batch_size, seq_len) — fully denoised sequences
            reward:    Tensor (batch_size, num_tasks) — per-task oracle scores
            childSequences: list[str] — detokenized DNA strings
        """

        x_rollout = self.estimate_x0_sequences(x_children, parent_timestep + 1, eps)

        # Detokenize full sequences and extract enhancer-only portions
        childSequences = dataloader_encode_CFG.batch_dna_detokenize(
            x_rollout.detach().cpu().numpy()
        )

        # Compute rewards with the oracle
        one_hot = F.one_hot(x_rollout, num_classes=5)[:, :, :4].float()

        with torch.no_grad():
            raw_pred = self.reward_model(one_hot.transpose(1, 2)).detach()
            self.oracle_call_counter += one_hot.shape[0]

        reward = raw_pred.squeeze(-1)  # (batch, tasks)
        if reward.ndim == 1:
            # Single-output oracle: keep a (batch, 1) shape.
            reward = reward.reshape(-1, 1)

        # Track per-task score histories for the relevant indices only
        for task_idx in self.relevant_task_indices:
            if task_idx not in self.per_task_scores:
                self.per_task_scores[task_idx] = []
            self.per_task_scores[task_idx].extend(
                reward[:, task_idx].cpu().numpy().tolist()
            )

        return x_rollout, reward, childSequences

    def expand(self, parentNode, eps=1e-5):
        """
        Expand a leaf node: sample children from the diffusion model,
        roll out to completion, and evaluate with the reward model.

        Two expansion strategies:
          - "standard":       sample num_children, keep all (original behavior)
          - "reward_guided" / "policy_guided" / "hybrid_guided":
                              sample a large pool (lookahead_pool_size),
                              roll out + score all, prune to top num_children

        """
        assert parentNode.timestep < self.num_steps, \
            f"Cannot expand terminal node: timestep={parentNode.timestep}, num_steps={self.num_steps}"

        num_children = self.config.mcts.num_children
        maxChildReward = np.full_like(parentNode.maxReward, -np.inf)
        totalChildReward = np.zeros_like(parentNode.totalReward)

        num_rollout_steps = self.num_steps - parentNode.timestep
        if num_rollout_steps <= 0:
            raise RuntimeError(f"Invalid state: num_rollout_steps={num_rollout_steps}")

        # Build shared timestep schedule
        dt_base, t_start = self._build_rollout_schedule(parentNode, eps)

        x = parentNode.tokens["input_ids"].to(self.device)
        attn_mask = parentNode.tokens["attention_mask"].to(self.device)

        # ════════════════════════════════════════════════════════════════
        # Lookahead tree pruning: oversample → rollout → score → prune
        # ════════════════════════════════════════════════════════════════
        if self.child_sampling_method == "reward_guided" or self.child_sampling_method == "policy_guided" or self.child_sampling_method == "hybrid_guided":
            pool_size = self.lookahead_pool_size

            # 1) Sample a large candidate pool
            t_pool = t_start * torch.ones(pool_size, 1, device=self.device)
            p_x0_cache, x_candidates, sampling_logs = \
                self.mdlm.batch_cached_reverse_step_with_probs(
                    token_array=x, t=t_pool, dt=dt_base, batch_size=pool_size,
                    cond=self.target_class, gamma=self.guidance_scale,
                )
            sampling_logs_np = sampling_logs.detach().cpu().numpy()

            # 2) Roll out all candidates to completion and score with oracle
            x_rollout, reward, childSequences = self._rollout_and_score(
                x_candidates, parentNode.timestep, eps, pool_size,
            )

            # Compute specificities for the entire pool
            reward_np = reward.cpu().numpy()
            mingaps = np.array([
                self.compute_specificity(reward_np[i])[0]
                for i in range(pool_size)
            ])

            # 3) Rank candidates
            proposal_score, reward_component, policy_component = \
                self.rerank_diffusion_candidates(mingaps, sampling_logs_np)

            # 4) Build ranking DataFrame and keep top-K
            rank_df = pd.DataFrame({
                "candidate_idx": np.arange(pool_size),
                "mingap": mingaps,
                "log_prob": sampling_logs_np,
                "proposal_score": proposal_score,
            }).sort_values("proposal_score", ascending=False).reset_index(drop=True)

            top_idx = rank_df.head(num_children)["candidate_idx"].to_numpy(dtype=int)

            # 5) Add only top children to MCTS tree
            for idx in top_idx:
                raw_scores = reward_np[idx]
                childSeq = childSequences[idx]

                raw_specificity, normalized_specificity = \
                    self.compute_specificity(raw_scores)
                self.mingap_log.append(raw_specificity)

                # Cache in all_sequences (no Pareto front)
                self.all_sequences[childSeq] = {
                    "scores": self._select_scores(raw_scores),
                    "specificity": raw_specificity,
                    "normalized_specificity": normalized_specificity,
                    "token_ids": x_rollout[idx]
                }

                pareto_reward = self.updateParetoFront(childSeq, raw_scores, raw_specificity, x_rollout[idx])
                max_reward = np.array([normalized_specificity], dtype=np.float32)

                maxChildReward = np.maximum(maxChildReward, max_reward)
                totalChildReward += pareto_reward

                childTokens = {
                    "input_ids": x_candidates[idx].detach().cpu(),
                    "attention_mask": attn_mask.detach().cpu().clone(),
                }
                parentNode.addChildNode(
                    tokens=childTokens,
                    maxReward=max_reward,
                    totalReward=pareto_reward,
                    prob=float(np.exp(sampling_logs_np[idx])),
                )

            self.backprop(parentNode, maxChildReward, totalChildReward)
            return

        # ════════════════════════════════════════════════════════════════
        # Standard expansion: sample num_children, keep all
        # ════════════════════════════════════════════════════════════════
        t = t_start * torch.ones(num_children, 1, device=self.device)

        # Sample children from the diffusion model (first step always uses base dt)
        p_x0_cache, x_children, sampling_logs = self.mdlm.batch_cached_reverse_step_with_probs(
            token_array=x, t=t, dt=dt_base, batch_size=num_children,
            cond=self.target_class, gamma=self.guidance_scale,
        )
        child_probs = np.exp(sampling_logs.detach().cpu().numpy())

        # Roll out to completion and score
        x_rollout, reward, childSequences = self._rollout_and_score(
            x_children, parentNode.timestep, eps, num_children,
        )

        # Process each child
        for i in range(num_children):
            childSeq = childSequences[i]
            raw_scores = reward[i, :].cpu().numpy()

            # ── SoftMax Specificity ──
            raw_specificity, normalized_specificity = self.compute_specificity(raw_scores)
            self.mingap_log.append(raw_specificity)

            # Update all sequences cache
            self.all_sequences[childSeq] = {
                "scores": self._select_scores(raw_scores),
                "specificity": raw_specificity,
                "normalized_specificity": normalized_specificity,
                "token_ids": x_rollout[i]
            }

            pareto_reward = self.updateParetoFront(childSeq, raw_scores, raw_specificity, x_rollout[i])
            max_reward = np.array([normalized_specificity], dtype=np.float32)

            # Track Max reward instead of sum
            maxChildReward = np.maximum(maxChildReward, max_reward)
            totalChildReward += pareto_reward

            childTokens = {
                "input_ids": x_children[i],
                "attention_mask": attn_mask,
            }
            parentNode.addChildNode(
                tokens=childTokens, 
                maxReward=max_reward, 
                totalReward=pareto_reward,
                prob=child_probs[i]
            )

        self.backprop(parentNode, maxChildReward, totalChildReward)

    def backprop(self, node, maxChildReward, totalChildReward):
        """Backpropagate rewards through the path from leaf to root."""
        while node:
            node.updateNode(maxChildReward, totalChildReward)
            node = node.parentNode
