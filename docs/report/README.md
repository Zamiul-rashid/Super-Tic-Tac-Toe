# Hierarchical Neural Search and Population Training for Ultimate Tic-Tac-Toe

### An implementation study with a from-scratch training run and reproducible local evaluation

**Project:** Super Tic-Tac-Toe  
**Report date:** 6 October 2026  
**Status:** Engineering research report; not a peer-reviewed publication  
**Evidence cutoff:** From-scratch run through iteration 6000, its 13-entrant championship and its depth-10 AlphaBeta sweep (Sections 7–8.4). The historical training lineage is summarized through its own iteration 6000 (Section 8.5).  
**Code:** native build `20260918084249_63a72ea` for the from-scratch run and its evaluations; repository revision `493a2ea` at evaluation time. Archived historical evidence used earlier revisions, listed in [EVIDENCE.md](EVIDENCE.md).  
**Authors and affiliations:** To be supplied by the project contributors before external submission.

## Abstract

Ultimate Tic-Tac-Toe couples local tactical decisions with global strategic constraints: a move selects both a cell and the sub-board in which the opponent must respond. This report describes an implemented learning and search system that represents both scales explicitly. A 1,560,835-parameter convolutional encoder–decoder maps a canonical state to policy, state-value, and auxiliary action-value predictions. Batched prior-guided Monte Carlo tree search produces learning targets, a quota-controlled population supplies self-play, classical search, historical networks, and external opponents, and a loss-review step re-searches decisions from lost games with the current network. A C++ bitboard engine accelerates rules and search, while spawned CPU workers share one neural inference owner.

The headline experiment trains the network from scratch with the corrected search: 150,000 search-generated bootstrap games with a game-level holdout, followed by 6,000 online iterations (96,000 scheduled games) in two recorded segments, with a monotonically decaying learning rate that was re-planned once at the resume. In a 13-entrant, 1,560-game round robin, the final checkpoint ranks first with 168 wins, 57 draws, and 15 losses (81.9% score; pool-relative Bayesian Elo 2489 ± 74), although most of that Elo lead comes from games against the run's own earlier snapshots. It scores 67.5% (95% opening-pair interval 52.5–82.5%) against the final checkpoint of the project's earlier, repeatedly resumed training lineage, and 55% (35–75%) against the integrated uttt.ai model at 128 simulations. Against depth-10 AlphaBeta with a 50-million-node cap it scores 85% at 512, 1,024, and 2,000 simulations. The historical checkpoint scored 67.5% and 75.0% on the same 20 openings in two evaluation runs at 512 simulations, so a depth-10 difference between the two is not established. With 20 games per matchup, the run clearly beats every fixed baseline, weakly beats the historical endpoint head to head, and is level with uttt.ai within sampling error. These results do not establish an equal-compute advantage, the causal contribution of any single component, or which of the several differences between the two lineages caused the improvement.

**Keywords:** Ultimate Tic-Tac-Toe; Monte Carlo tree search; policy–value network; population training; reanalysis; reproducible evaluation.

## Reading guide

Sections 1–3 explain the problem and prior work. Sections 4–6 describe the implementation, including the loss-review reanalysis added since the previous version of this report (Section 5.5). Section 7 defines the two training lineages and the evaluation protocol. Section 8 presents the from-scratch run (8.1–8.4) and then condenses the historical lineage (8.5). Section 9 discusses limitations, and Section 10 maps the paper back to the repository. The [evidence guide](EVIDENCE.md) records data selection, provenance, figure generation, and hashes. The [training guide](../training.md), [testing guide](../testing.md), and [engine guide](../../engines/README.md) remain the operational documentation.

## 1. Introduction and problem statement

Ordinary Tic-Tac-Toe is a small local placement game. Ultimate Tic-Tac-Toe nests nine such boards inside a larger 3×3 board. Winning a local board claims one position on the macro-board; claiming a macro-board line wins the game. The unusual constraint is that the local cell chosen on one move determines the opponent's next sub-board. A locally attractive move may therefore send the opponent into an immediately winning position elsewhere. The learning problem is to evaluate these coupled consequences without expanding every possible continuation.

The implementation uses the **closed completed-board variant**: won or drawn sub-boards cannot receive further moves. If a move directs the opponent to a closed sub-board, the opponent may choose any open sub-board. A drawn local board does not count as a win for either player. The game ends when a player wins a macro-board line or all local boards are closed. These are the rules implemented in [`State`](../../sttt/env.py), and they define the task throughout this report.

Let a state be $s=(C,B,t,f,r)$, where $C$ contains 81 cell occupancies, $B$ contains nine local-board outcomes, $t\in\{-1,+1\}$ is the player to move, $f\in\{-1,0,\ldots,8\}$ identifies the forced board or free choice, and $r$ is the terminal result, if any. An action is $a=9b+c$, with board index $b$ and local cell index $c$. Only empty cells on permitted open boards belong to the legal action set $\mathcal A(s)$. Terminal payoffs are $+1$, $0$, and $-1$ for a win, draw, and loss from the selected player's perspective.

The practical objective is to train a useful game-playing agent under bounded search and hardware resources while keeping its evaluation trustworthy. Five engineering questions follow:

1. How should a network represent both local cells and macro-board structure?
2. How can search improve move selection and produce targets for learning?
3. How can training cover diverse opponents without silently changing its curriculum?
4. How can checkpoint strength be measured without confusing search budget, opening selection, or integration failures with learning progress?
5. Can the full pipeline, run once from scratch with the corrected search, match or exceed a checkpoint produced by a repeatedly resumed and modified training history?

## 2. Scope and contributions

The contribution is an integrated, inspectable implementation and a documented training run, not a new reinforcement-learning algorithm. The repository combines:

- A hierarchical convolutional policy–value network with an auxiliary action-value head and a shared state encoding across Python and C++.
- Batched PUCT search with subtree reuse, exact terminal-proof propagation, and reversible reduction of exploration toward weak-looking branches.
- Native rules and search, process-based game generation, and a central inference service that can run on CPU or CUDA.
- Search-generated bootstrap data with a game-level holdout, online training against an explicitly configured opponent population, and loss-review reanalysis of decisions from lost games.
- Checkpoint freezing, mirrored seat assignments, per-game records, pinned benchmark snapshots, and opening-pair uncertainty estimates.

The new evidence in this version is a complete from-scratch run (Sections 7.1 and 8.1–8.4): bootstrap data, pretraining, 6,000 online iterations, a 13-entrant championship that places the final checkpoint and five earlier snapshots against the historical lineage's final checkpoint and six fixed opponents, and a three-budget depth-10 AlphaBeta sweep run with the same openings as the historical checkpoint's sweep.

Several ingredients deliberately follow existing work. The board-aware stride-3 design and auxiliary action-value learning are influenced by uttt.ai, search-guided policy/value learning follows the AlphaZero family, and loss-review reanalysis is a narrow variant of the Reanalyse idea. Distinguishing implementation work from algorithmic novelty is essential to an accurate account.

![Two-panel methodology figure showing hierarchical state processing, three prediction heads, population search, replay targets, optimization, and paired evaluation.](figures/methodology.png)

*Figure 1. System methodology. Panel (a) summarizes micro-to-macro reasoning and the policy, action-value, and state-value outputs. Panel (b) connects game generation to replay, optimization, checkpointing, and evaluation. The two skip paths supply micro features and input planes to the decoder's fusion operation. The feature bars and board examples are schematic, not measurements. This illustration was generated with an image-generation workflow using an academic figure as a style reference; the exact tensor specification is given in Table 2. It predates the reanalysis step of Section 5.5.*

## 3. Literature review and existing solutions

### 3.1 Classical search and Monte Carlo planning

AlphaBeta pruning accelerates minimax search by omitting branches that cannot alter the current backed-up decision. Its efficiency depends on move ordering and the structure of the searched tree. A depth-limited implementation still depends on its evaluation function at the frontier; a depth cap is not proof that a game has been solved. Here AlphaBeta supplies both a training opponent and a reference at explicit depth/node limits. [Knuth and Moore, 1975](https://www.sciencedirect.com/science/article/pii/0004370275900193).

UCT applies bandit-style selection to Monte Carlo tree planning, balancing exploitation and exploration. It provides a useful conceptual starting point for search that allocates simulations adaptively. Our neural search uses a policy-prior exploration term, whereas the selected OpenSpiel baseline uses rollout evaluation; they should not be described as identical search algorithms with interchangeable simulation counts. [Kocsis and Szepesvári, 2006](https://aima.cs.berkeley.edu/~russell/classes/cs294/s11/readings/Kocsis%2BSzepesvari:2006.pdf).

### 3.2 AlphaZero-style policy improvement and reanalysis

AlphaZero established a general recipe in which a neural policy and value guide search, and self-play supplies subsequent training data. The relevant connection is iterative improvement between a learned evaluator and a stronger search policy. Our implementation adopts that family of ideas but incorporates handcrafted bootstrap search, a heterogeneous opponent population, an auxiliary Q objective, and local engineering choices. It is not a reproduction of AlphaZero's compute regime or reported results. [Silver et al., 2017](https://arxiv.org/abs/1712.01815).

Reanalyse, introduced with MuZero Unplugged, recomputes improved training targets for already-collected data by running search with the current model. Our loss-review step (Section 5.5) borrows only the core idea of re-searching stored positions with the latest network. It differs in scope: it uses the real game rules rather than a learned model, revisits only sampled decision points from recently lost games, and adds the refreshed rows alongside the original ones instead of replacing a dataset's targets. [Schrittwieser et al., 2021](https://arxiv.org/abs/2104.06294).

### 3.3 Hierarchical convolutional models

U-Net introduced a contracting and expanding architecture for spatial prediction. Here the name describes a compact encoder–decoder adapted to the board's 9×9 and 3×3 scales, not a biomedical segmentation model. Residual blocks support repeated transformations without discarding their input features. Group normalization avoids dependence on batch-wide running statistics, which is useful when the same network serves small search requests and larger optimizer batches. These are design rationales; this report contains no normalization or architecture ablation demonstrating that these choices improve game strength. [Ronneberger et al., 2015](https://arxiv.org/abs/1505.04597); [He et al., 2015](https://arxiv.org/abs/1512.03385); [Wu and He, 2018](https://arxiv.org/abs/1803.08494).

### 3.4 uttt.ai

Arno Waczynski's uttt.ai is an AlphaZero-like Ultimate Tic-Tac-Toe system with a browser interface and a published neural-search implementation. Its documented procedure uses an initial MCTS-generated dataset followed by neural-search data. The project describes masked policy learning, an auxiliary action-value objective, and a state-value target based on search estimates. Its published evaluation uses its own hardware, opponents, and budgets; those results cannot be transplanted into this repository's leaderboard. [uttt.ai upstream project](https://github.com/arnowaczynski/utttai).

Our repository vendors the Python reference at revision `622dae66b18198f6f12aef0a0bccd5bd40de2d8e` and uses the deployed stage-2 ONNX model through a persistent process adapter. The upstream Apache-2.0 license and provenance are preserved. The local adapter uses CPU inference, exploration strength 2.0, and a fresh search root per move. The tested `utttai-128` entrant is this specific integration at 128 simulations, not a measurement of every mode available in the upstream browser. See [vendored provenance](../../engines/vendor/utttai/PROVENANCE.md) and [adapter source](../../sttt/utttai_wrapper.py).

### 3.5 Google DeepMind OpenSpiel

OpenSpiel is a general research framework containing game environments, search algorithms, and reinforcement-learning tools. It is not one trained Ultimate Tic-Tac-Toe agent. Our use of it is much narrower: the official compiled Ultimate Tic-Tac-Toe environment plus Python MCTS with a random-rollout evaluator. A result against that configuration says nothing about all algorithms or agents that could be built with OpenSpiel. [Lanctot et al., 2019](https://arxiv.org/abs/1908.09453); [OpenSpiel overview](https://openspiel.readthedocs.io/en/latest/intro.html).

The upstream game represents a free-choice turn as a board-selection decision followed by a cell-selection decision. Our adapter translates a local action into those steps and synchronizes opening and opponent moves. Thus the configured 100 simulations are **per OpenSpiel decision**, and a free-choice turn may involve two searches. It uses `RandomRolloutEvaluator(1)` and `solve=True`. [Upstream game source](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/games/ultimate_tic_tac_toe/ultimate_tic_tac_toe.cc); [upstream MCTS](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/algorithms/mcts.py); [local adapter](../../sttt/bots.py).

### 3.6 What differs in this implementation?

**Table 1. Scope and mechanism comparison.** The uttt.ai column describes the pinned source and local integration; the OpenSpiel column describes only the selected baseline. Architectural differences are not evidence of superior strength.

| Dimension | This repository | Integrated uttt.ai | Selected OpenSpiel baseline |
| --- | --- | --- | --- |
| Primary role here | Trainable local agent and experiment pipeline | Published external neural-search opponent | General framework used as a rollout-search opponent |
| Network input | 289 canonical features reshaped into eight spatial planes | Four spatial input planes in the vendored network | No learned network in this configuration |
| Representation | 64-channel micro features, 128-channel macro features, residual blocks, skip fusion | Board-aware encoder/decoder with its own widths and blocks | Official game state and rollout evaluator |
| Normalization | GroupNorm | BatchNorm in the vendored network | Not applicable |
| State-value target | Final game outcome from the state's player perspective | Search-derived state-value targets in upstream training code | Rollout returns |
| Auxiliary supervision | Visited-action Q regression | Action-value learning in upstream training | None in this configuration |
| Online curriculum | Quota-controlled mixed population plus loss-review reanalysis | Frozen stage-2 opponent here | No online learning here |
| Search integration | Native/Python PUCT; batching and retained subtrees | Published NMCTS; fresh root per local adapter move | UCT-style MCTS, random rollouts, solved-node handling |
| Budget in championship | 512 simulations per search request | 128 simulations per move | 100 simulations per board/cell decision |
| User interface | CLI, report tooling, and a self-hosted browser frontend ([web guide](../web.md)) | Upstream browser application | Framework APIs |

The upstream tensor and loss details can be checked directly in the pinned [network](../../engines/vendor/utttai/utttpy/selfplay/policy_value_network.py) and [loss](../../engines/vendor/utttai/utttpy/selfplay/policy_value_loss.py) source. The specialization here is the particular combination of representation, search infrastructure, resumable population training, and auditable experiment tooling.

## 4. State representation and network architecture

### 4.1 Canonical encoding

The encoder expresses the position relative to the player to move:

$$d = 81\times3 + 9\times4 + 10 = 289.$$

The cell channels indicate empty, mine, and theirs. Four board-status channels indicate open, mine, theirs, and drawn. The final ten features encode either unrestricted board choice or one of nine forced boards. This perspective convention lets one model serve both players without learning separate color-specific values. Legal moves are represented separately by an 81-element Boolean mask. See [`encoding`](../../sttt/encoding.py), re-exported by [`learning`](../../sttt/learning.py).

The network converts the flat vector into eight 9×9 planes: three cell planes, four broadcast board-status planes, and one forced-board plane. A forced board activates its 3×3 region; free choice activates the whole plane. Action ordering remains board-major, so outputs are permuted back from spatial raster order to the shared 81-action representation.

### 4.2 Micro-to-macro-to-micro computation

**Table 2. Default U-Net configuration**, directly derived from [`sttt/unet.py`](../../sttt/unet.py). Shapes omit the batch dimension.

| Stage | Operation | Output shape |
| --- | --- | --- |
| Input | Reshape/broadcast canonical encoding | $8\times9\times9$ |
| Stem | 3×3 convolution, GroupNorm(8), ReLU | $64\times9\times9$ |
| Micro reasoning | Two residual convolutional blocks | $64\times9\times9$ |
| Board aggregation | 3×3 convolution with stride 3, GroupNorm, ReLU | $128\times3\times3$ |
| Macro reasoning | Three residual convolutional blocks | $128\times3\times3$ |
| Upsampling | 3×3 transposed convolution with stride 3, GroupNorm, ReLU | $64\times9\times9$ |
| Fusion input | Concatenate micro features, upsampled features, and input planes | $136\times9\times9$ |
| Fusion output | 3×3 convolution, GroupNorm, ReLU | $64\times9\times9$ |
| Policy head | 1×1 convolution and action permutation | 81 logits |
| Action-value head | 1×1 convolution, permutation, tanh | 81 values |
| State-value head | Flatten macro features; linear 1152→256→1; ReLU then tanh | One value |

The default network contains **1,560,835 trainable parameters**, also recorded in the training logs of both lineages. Its stride-3 aggregation aligns each local board with one macro location. The decoder combines global context with local detail so that the policy still selects individual cells. The value head reads the macro representation before decoding. The Q head supplies an auxiliary learning objective; the standard inference interface returns policy and state value, so normal move selection is not simply taking the largest predicted Q value.

The repository also supports an MLP and a fully connected residual network. Every checkpoint evaluated in this report is a U-Net, so no controlled MLP-versus-U-Net conclusion is available.

## 5. Search and learning methodology

### 5.1 Prior-guided tree search

Search retains visit counts, accumulated values, priors, and optional solved outcomes. Its base selection rule has the PUCT form

$$a^* = \arg\max_{a\in\mathcal A(s)}\left[Q(s,a)+c_{\mathrm{puct}}P(s,a)\frac{\sqrt{N(s)+1}}{1+N(s,a)}\right].$$

The implementation extends this expression with in-flight accounting for batched leaf evaluation and a soft exploration weight. Values use the player-to-move perspective; backing up through alternating turns changes their sign. Legal actions are masked before neural probabilities are used. During training, root priors are mixed with Dirichlet noise, and early moves are sampled from the search distribution; later moves select its maximum. The defaults use $c_{\mathrm{puct}}=1.5$, Dirichlet concentration 0.3, and 25% root-noise mixing. See [Python search](../../sttt/search.py), [native MCTS](../../cpp/src/mcts.cpp), and [self-play](../../sttt/selfplay.py).

Subtree reuse retains the branch reached after a move and can reduce repeated work on later turns. Therefore a request for 512 simulations does not necessarily describe 512 entirely fresh visits in an empty tree. Proof propagation is restricted to terminal outcomes and logical propagation through children: a neural prediction is not a proof. A proven root can stop search early. Soft pruning downweights exploration of sufficiently visited, lower-valued branches and periodically revisits neglected choices; it does not certify those branches as losing.

### 5.2 Bootstrap before online learning

[`sttt/bootstrap.py`](../../sttt/bootstrap.py) implements a three-stage path:

1. Generate games using model-free native MCTS, optionally against native AlphaBeta opponents.
2. Save state encodings, search policies, legal masks, final outcomes, visited-action values, and provenance in dataset shards.
3. Fit a fresh network and emit a checkpoint containing weights, optimizer state, and warm replay for the online trainer.

For the from-scratch run, the generator played **150,000 games** (75,012 MCTS self-play games and 74,988 games against AlphaBeta at depths 4–6), with 512 native MCTS simulations per move, ten workers, and seed 7. The 300 shards contain 5,963,024 positions. The pretrainer loaded a uniform random sample of 4,000,000 of those positions (seed 0), held out 2% of the games, and fitted a fresh U-Net for four epochs over the rest (batch 1,024; 3,827 optimizer steps per epoch, 15,308 in total) with AdamW, mixed precision, a 100-step linear warm-up, and cosine decay from $3\times10^{-4}$ to $10^{-5}$, and wrote 200,000 warm replay rows into the starting checkpoint.

The holdout is **split by complete game**: no game contributes positions to both training and validation. The earlier report could only claim a position-level holdout for the historical bootstrap, where adjacent positions from one trajectory could fall on both sides of the split. This change is in revision `63a72ea`, which produced the native build used throughout the from-scratch run.

### 5.3 Population training

Each online iteration schedules 16 games, collects search targets, appends replay rows, performs 100 optimizer updates, and saves resumable state. The baseline curriculum is specified in [`configs/population/baseline.json`](../../configs/population/baseline.json); both lineages used it.

**Table 3. Configured games per 100 scheduled games.** Quotas continue across iteration boundaries rather than being independently rounded in each 16-game iteration.

| Family | Quota | Budget or role |
| --- | ---: | --- |
| Self-play | 30 | Learner search on both sides |
| uttt.ai | 25 | 64 / 128 / 256 simulations |
| AlphaBeta | 25 | Depth 4–8; 100k / 250k / 500k node caps |
| Historical networks | 10 | 128 / 256 / 512 simulations |
| Best-checkpoint slot | 5 | Historical/best reference; not automatic promotion |
| Tactical variants | 2 | Limited tactical search |
| OpenSpiel | 1 | 128 / 256 / 512 / 1024 simulations per decision |
| Threat/blocking | 1 | Defensive tactical variation |
| Behavioral styles | 1 | Simple policies with bounded noise |

Configured, requested, and actual families are not always identical. Historical slots resolve to self-play when no snapshot exists yet, and the best slot resolves to a historical model. The trainer logs these distinctions and stores the population cursor and configuration hash. In opponent games it records learner positions; in self-play it records both sides. A percentage of games is therefore not a percentage of replay positions or sampled optimizer examples.

![Configured, requested, and actual game-family shares across the from-scratch run.](figures/population-composition-scratch.png)

*Figure 2. Population composition across all 6,000 iterations of the from-scratch run (96,000 scheduled games). Bars distinguish configuration quotas from recorded requests and actual opponent families. Recorded requests and actual families differ mainly because best-checkpoint requests are played by historical networks; early history requests fell back to self-play before the first snapshots existed.*

Over the whole run, 25.0% of games went to uttt.ai, 25.0% to AlphaBeta, 30.2% to self-play, and 14.9% to historical networks (including the best-checkpoint slot), matching the configured quotas within that resolution.

### 5.4 Training objectives

For a replay sample, let $\pi$ be the search policy, $z$ the final outcome from the state's player perspective, $q_a$ a backed-up root-child value, and $m_a^Q$ indicate a visited or proven action with a Q target. The model predicts masked policy $p_\theta$, state value $v_\theta$, and auxiliary action values $\hat q_\theta$. For a minibatch of size $B$, the implemented objective is

$$\mathcal L_\pi=-\frac1B\sum_{i=1}^B\sum_{a\in\mathcal A(s_i)}\pi_{i,a}\log p_\theta(a\mid s_i),$$

$$\mathcal L_v=\frac1B\sum_{i=1}^B(v_\theta(s_i)-z_i)^2,$$

$$\mathcal L_Q=\frac{\sum_{i,a}m^Q_{i,a}(\hat q_\theta(s_i,a)-q_{i,a})^2}{\sum_{i,a}m^Q_{i,a}},\qquad
\mathcal L=\mathcal L_\pi+\mathcal L_v+\mathcal L_Q.$$

If no Q targets are present, the Q term is omitted. It is normalized by the number of available action targets, not by all 81 actions. The outcome target uses $z=r\,t$; the Q target comes from root-child search statistics with the appropriate perspective conversion. AdamW applies its weight decay separately from the explicit loss expression. The online trainer checks finite loss and clips the gradient norm at 1.0. See [`policy_value_loss`](../../sttt/learning.py) and [`root_action_values`](../../sttt/search.py).

Symmetry augmentation transforms the state, policy, legal mask, Q values, and Q mask consistently under board rotations/reflections. Although stratified replay is implemented, every online log in this report records **uniform** replay sampling, so these results cannot be attributed to stratified sampling.

### 5.5 Loss-review reanalysis

After an iteration's games finish, [`sttt/reanalysis.py`](../../sttt/reanalysis.py) re-searches sampled decision points from games the learner lost, with the current network, and adds the refreshed rows to replay. In the from-scratch run it used the defaults:

- **What is reviewed:** learner losses (decisive self-play games count as losses), at decisions by both the learner and the opponent.
- **Budget:** at most 0.25 × the iteration's new positions; 2,048 simulations per reanalysed position, four times the learner's search budget.
- **Priority:** an opponent counts as *strong* while the learner's running score against that opponent and budget is below 0.5. Losses to strong opponents fill the budget first.
- **Targets:** the reanalysed row carries the stronger search's visit policy, root Q targets and mask, and the game outcome as its value target. Opponent positions receive the search policy, never a one-hot of the move played.

A position is a *suspected mistake* when the most-visited alternative's Q exceeds the played move's Q by more than 0.3, and *proven* only when both values are exact proof values. Normal rows from every game stay in replay, so training never sees only losses.

Across the run, reanalysis added 726,476 rows: 135,599 in the first segment and 590,877 in the second. It flagged 27,245 suspected mistakes, of which only 6 were proven. Reanalysed rows formed roughly a fifth of sampled optimizer examples once the replay buffer had turned over: 19.6% at iteration 3000 and 17.9% at iteration 6000. Reanalysis was enabled for the whole from-scratch run but only for the last 863 iterations of the historical lineage (Section 7.1), so it is one of several confounded differences between them. No ablation isolates its effect.

## 6. Systems implementation

### 6.1 Native rules and search

The native engine stores local occupancies in compact bitboards and uses lookup-based line detection. Its packed `BoardState` has a compile-time asserted size of 46 bytes. This is the native structure size, not the total Python object size or the memory consumed by a search tree. The engine supports legal move generation, transitions, encoding, AlphaBeta, and MCTS through bindings used by the Python orchestration layer. See [core engine](../../cpp/include/sttt_core.hpp) and [binding adapter](../../sttt/cpp_env.py).

Performance claims require separating primitive kernels, rollout-only search, dummy neural callbacks, and real network inference. The [native benchmark report](../engineering/cpp-benchmarks.md) distinguishes these workloads. Its large primitive speedups are not presented here as equivalent end-to-end training speedups.

### 6.2 Parallel generation with centralized inference

Workers are created with multiprocessing `spawn`. They own search trees and game state, while the parent process batches inference requests and owns the model. The model stays fixed during the game-generation phase; optimization starts after the iteration's games and reanalysis finish. This is not an asynchronous actor–learner architecture with continuously changing weights.

![Worker processes send search leaves to a batched inference owner, which returns policy and value predictions.](figures/inference-flow.png)

*Figure 3. Inference ownership and iteration phases. Search runs in CPU workers; the inference owner may use CPU or CUDA. Inference time is part of the self-play phase and must not be added to self-play wall time as though it were a separate sequential stage. Worker times can overlap.*

The from-scratch run used the native backend, CUDA mixed precision, 16 games per iteration, 512 requested simulations, leaf batches of 64, 100 optimizer steps per iteration, and a 200,000-position replay buffer. Its first segment used ten workers on an RTX 4090 that was shared with unrelated GPU jobs; its second segment used 16 workers, one per scheduled game, on an otherwise idle GPU. Each iteration plays exactly 16 games, so additional workers would be idle. The second segment's median iteration took 14.35 s; the stage medians are 8.9 s self-play, 3.4 s reanalysis, and 1.0 s optimization. An operator spot check during this segment (not part of the archived evidence) found the CPU about 80% idle and the GPU about 12% busy, so the longest game in each iteration, not core count, bounds self-play time.

### 6.3 Resume state and provenance

Full online checkpoints include model and optimizer state, replay data, RNG state, scaler state, learning-rate schedule state, population cursor, and configuration metadata. Small `model-*.pt` snapshots are retained for opponents and evaluations; `--pin-every` exempts benchmark milestones from pruning. A weights-only snapshot is not equivalent to a full continuation checkpoint. Writes use a temporary file followed by replacement.

A resume continues the saved learning-rate schedule unless `--reset-lr-schedule` explicitly starts a new, recorded phase; a changed `--lr` without that flag is refused rather than applied mid-curve. The launchers freeze the input checkpoint into the new run directory and never write into an existing run. Evaluation manifests record hashes, settings, environment information, resolved entrant configurations, and per-game output locations.

### 6.4 Optional opponent adaptation

[`sttt/opponent.py`](../../sttt/opponent.py) implements a persistent mixture over random, center, corner, local-win, and global-win behavioral policies. Observed moves update log weights; the mixture's contribution is conservatively capped. Search can use that profile at opponent nodes, and minimax proof handling changes when an explicitly fallible opponent model is active. This feature is implemented but not evaluated here; no championship in this report measures personalized adaptation. Broader claims in the [adaptive-agent research document](../research/adaptive-agent.md) remain research direction.

## 7. Experimental design and evidence

### 7.1 Two training lineages

The report compares two separately trained networks that share the architecture, population configuration, and loss but not their histories.

**Table 4. Training lineages.** "Historical" is the project's original lineage, partly reported in the previous version of this paper; "from-scratch" is the new run.

| Property | Historical lineage | From-scratch run |
| --- | --- | --- |
| Bootstrap data | Run named `unet-bootstrap-100k`; game count not independently attested | 150,000 games, 5,963,024 positions, of which a 4,000,000-position random sample was used |
| Pretraining holdout | Position-level | Game-level |
| Pretraining | 10 epochs, 9,570 steps | 4 epochs, 15,308 steps |
| Online segments to iteration 6000 | 102,400 scheduled games by the population cursor, in at least six segments: 187–1806 and 1807–4193 (archived), iterations 4194–4785 in segments whose metrics are not preserved here, 4786–4947 (8 workers), 4948–5137 (16 workers), 5138–6000 (16 workers, reanalysis) | 96,000 scheduled games in two segments: 1–1090 (10 workers) and 1091–6000 (16 workers) |
| Learning-rate schedule | Several phases; the last is cosine from $2\times10^{-4}$ toward $10^{-5}$ over 2,500 iterations, unfinished at 6000 (learning rate $4.45\times10^{-5}$) | Cosine from $10^{-3}$; at 1090 a recorded new phase continues from the reached rate ($7.111\times10^{-4}$) and decays to $10^{-5}$ at iteration 6000 |
| Reanalysis | Iterations 5138–6000 only | All 6,000 iterations |
| Code during training | Several earlier revisions up to iteration 4785; from 4786 on, the same native build `63a72ea` as the from-scratch run, which includes the batched-search budget fix (`ba150bf`) | Native build `63a72ea` throughout |
| Final checkpoint SHA-256 prefix | `e943b3ba` | `fb4c810e` |

The from-scratch run's first segment stopped at iteration 1090 without an error in its log; the system journal for that date is no longer available, so the cause is unrecorded. The second segment resumed from the full iteration-1090 checkpoint. Because the original schedule would have reached its floor at iteration 3000, the resume started a recorded new phase at the already-reached learning rate and stretched the decay to iteration 6000. No iteration was repeated or skipped (Figure 6c shows the junction).

The two lineages therefore differ in bootstrap data, holdout, schedule, worker counts, reanalysis exposure, and code revision. A comparison between their final checkpoints is a comparison of two complete training histories, not an ablation of any one difference.

### 7.2 Evaluations

**Table 5. Evaluations used in this report.** All except the in-training benchmark use the frozen-checkpoint harness in [`scripts/evaluation_suite.py`](../../scripts/evaluation_suite.py) with the native AlphaBeta; the in-training benchmark used the trainer's inline evaluator, Python AlphaBeta, and Python search (Section 8.4). 512 learner simulations unless stated, two-ply random openings, and mirrored seats.

| Evaluation | Candidate | Entrants / budgets | Games | Seed | Section |
| --- | --- | --- | ---: | ---: | --- |
| 13-entrant championship | From-scratch 6000 | 6 fixed opponents; historical 6000; from-scratch 1000–5000 | 1,560 (20 per matchup) | 4242 | 8.3 |
| Depth-10 sweep | From-scratch 6000 | AlphaBeta d10, 50M nodes; 512 / 1,024 / 2,000 simulations | 60 | 4242 | 8.4 |
| Depth-10 sweep | Historical 6000 | Same | 60 | 4242 | 8.4 |
| 7-entrant championship | Historical 6000 | 6 fixed opponents | 420 | 4242 | 8.5 |
| In-training benchmark | From-scratch 1000 | Python AlphaBeta d10, 50M nodes; 512 simulations | 20 | 42 | 8.4 |
| Archived championships and sweeps | Historical 1806, 4193, 4530 | See Section 8.5 | — | — | 8.5 |

The six fixed opponents are AlphaBeta at depths 6 and 4 (50-million-node caps), the tactical and threat-block bots, OpenSpiel MCTS at 100 simulations per decision, and uttt.ai at 128 simulations per move. In the 13-entrant championship the candidate ran its network on CUDA and the six other repository checkpoints on CPU, all at 512 simulations with leaf batch 16 and the native backend; the device difference affects speed, not search budget. uttt.ai ran its ONNX model on CPU at 128 simulations per move. The 13-entrant championship and the from-scratch sweep ran on an otherwise idle machine after training finished. The historical 6000 evaluations also ran after their training had finished, but other load on the machine at that time was not recorded. The iteration-4530 championship, by contrast, ran alongside training.

### 7.3 Pairing and statistics

For each opening pair, the same board position is played with the agents' seats exchanged. This is seat mirroring, not a geometric board reflection. The tournament derives a deterministic seed for each matchup from the base seed; it does not use one identical opening corpus for all opponents. Each depth-10 sweep uses one shared opening corpus at seed 4242, so the two 6000 sweeps face identical openings.

![Frozen inputs, seeded openings, swapped seats, and bootstrap resampling of opening-pair scores.](figures/evaluation-flow.png)

*Figure 4. Evaluation methodology. The independent resampling unit is the opening pair. Retaining the pair prevents treating the two seat-swapped games as unrelated samples.*

Define a game's score as $y\in\{1,\tfrac12,0\}$ for win, draw, or loss. The aggregate score is

$$\hat S=\frac{W+\tfrac12D}{W+D+L}.$$

For pair $j$, average the two game scores, $\bar y_j=(y_{j,1}+y_{j,2})/2$. The report resamples the ten pair means with replacement 10,000 times using seed 4243 and reports the 2.5th and 97.5th percentiles. Saved sweep intervals are independently reproduced from the bundled game rows. Championship intervals are report-derived using the same procedure.

A perfect observed score yields a degenerate empirical bootstrap interval. That is a property of resampling a small, uniform sample, **not certainty of winning every future game**. A single score is distinguishable from 50% only when its interval excludes 50%. Two separately estimated scores need a difference interval: where two evaluations share openings, as the two 6000 sweeps do, the report bootstraps the per-pair difference; otherwise overlapping intervals are left unresolved. Bayesian Elo values come from the repository's rating implementation, are anchored at AlphaBeta d4 = 1500, and describe only the pool, budgets, and openings in which they were estimated.

### 7.4 Training-log selection

The from-scratch figures use all 6,000 full training records from the two segments' `metrics.jsonl` files (1,090 and 4,910 records, no duplicates), 96,000 scheduled games in total. Policy and state-value loss components and the learning rate are parsed from the matching `train.log` lines, because `metrics.jsonl` records only the combined and Q losses. One additional record, at iteration 1000, holds the 22,517 s overhead of the inline depth-10 benchmark and is excluded from training rows and timing. Median iteration time is 96.6 s in the first segment (shared GPU) and 14.35 s in the second; the recorded training time totals 29.7 h and 19.7 h. These are wall-clock measurements under the stated conditions, not a hardware-normalized training budget.

## 8. Results

### 8.1 From-scratch bootstrap fitting

![Training and game-holdout policy, state-value, and action-value losses over four pretraining epochs.](figures/pretraining-losses-scratch.png)

*Figure 5. Pretraining losses for the from-scratch run. The holdout consists of complete games, so these curves measure fit on unseen games drawn from the same generator, not strength.*

Training policy cross-entropy falls from 1.587 to 1.484 and holdout policy loss from 1.707 to 1.675. Holdout state-value MSE moves from 0.481 to 0.464 and holdout Q MSE from 0.0182 to 0.0142. The policy holdout gap (0.19 after four epochs) is slightly smaller than in the historical position-level split (0.22 after ten). Because the two splits differ in kind and the datasets differ in size and mix, these numbers do not compare the two bootstrap networks' quality.

### 8.2 Online dynamics

![Policy loss, value and Q losses, learning rate, and seconds per iteration across the from-scratch run's 6,000 iterations.](figures/training-dynamics-scratch.png)

*Figure 6. Online training dynamics of the from-scratch run. Thin lines are raw per-iteration values; heavy lines are 100-iteration trailing means. The dashed vertical line marks the resume at iteration 1091. Panel (d) is logarithmic. Losses arise from a changing replay distribution and opponent population, so lower loss is not by itself a strength metric.*

Policy loss falls quickly from about 1.72 to 1.33 within the first 700 iterations, then declines slowly to 1.268 at iteration 6000. State-value MSE falls from about 0.5 to 0.21 by iteration 500 and stays near that level until about iteration 3,500. It then rises steadily, reaching 0.368 at iteration 6000 as the learning rate decays below about $4\times10^{-4}$. Action-value MSE rises early to about 0.07 and later declines to 0.037.

The rising value loss coincided with the highest-rated checkpoint (Section 8.3), so it was not accompanied by a measurable loss of strength in this pool. The historical lineage shows the same pattern: its state-value MSE was flat near 0.22 over iterations 4786–5137 and rose from 0.23 to 0.35 during its reanalysis segment (5138–6000). One plausible reading is that the learner's opponents became harder to predict: history slots draw on the run's own increasingly strong snapshots, and reanalysis concentrates on positions from losses to strong opponents. The logs cannot separate that explanation from a genuine degradation of the value head masked by search. Distinguishing them would need a fixed held-out position set evaluated at each snapshot, which neither lineage recorded.

Iteration time drops from a median of 96.6 s to 14.35 s at the resume. Median stage times fell from 41.9 s self-play, 36.0 s reanalysis, and 17.5 s optimization to 8.9 s, 3.4 s, and 1.0 s. Optimization runs only on the GPU, and reanalysis rarely had more than nine tasks, fewer than either worker count, so GPU contention in the first segment, not the change from ten to 16 workers, dominated the difference.

### 8.3 Thirteen-entrant championship

**Table 6. From-scratch iteration 6000 against each opponent.** 20 games per opponent; score counts a draw as half a win. Intervals are report-derived opening-pair bootstrap estimates (seed 4243), not a multiple-comparison test.

| Opponent | Wins | Draws | Losses | Score | 95% pair-bootstrap interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| AlphaBeta d6 | 17 | 2 | 1 | 90.0% | 77.5–100% |
| AlphaBeta d4 | 20 | 0 | 0 | 100.0% | 100–100%* |
| Tactical | 20 | 0 | 0 | 100.0% | 100–100%* |
| Threat-block | 20 | 0 | 0 | 100.0% | 100–100%* |
| OpenSpiel MCTS, 100/decision | 20 | 0 | 0 | 100.0% | 100–100%* |
| uttt.ai stage 2, 128/move | 6 | 10 | 4 | 55.0% | 35–75% |
| Historical 6000 | 9 | 9 | 2 | 67.5% | 52.5–82.5% |
| From-scratch 1000 | 13 | 5 | 2 | 77.5% | 62.5–92.5% |
| From-scratch 2000 | 14 | 6 | 0 | 85.0% | 72.5–97.5% |
| From-scratch 3000 | 12 | 6 | 2 | 75.0% | 60–87.5% |
| From-scratch 4000 | 10 | 8 | 2 | 70.0% | 55–82.5% |
| From-scratch 5000 | 7 | 11 | 2 | 62.5% | 47.5–77.5% |
| **All candidate games** | **168** | **57** | **15** | **81.9%** | Not pooled across heterogeneous opponents |

*Degenerate intervals reflect identical scores in the observed sample, not zero uncertainty.*

**Table 7. Championship leaderboard** (1,560 games, 3,591 s). Bayesian Elo with 95% interval, pool-relative, anchored at AlphaBeta d4 = 1500.

| Rank | Entrant | Elo | Score | W–D–L |
| ---: | --- | ---: | ---: | --- |
| 1 | From-scratch 6000 | 2489 ± 74 | 81.9% | 168–57–15 |
| 2 | uttt.ai, 128 simulations | 2385 ± 69 | 74.2% | 140–76–24 |
| 3 | Historical 6000 | 2382 ± 69 | 74.0% | 148–59–33 |
| 4 | From-scratch 4000 | 2329 ± 68 | 69.8% | 142–51–47 |
| 5 | From-scratch 5000 | 2321 ± 68 | 69.2% | 138–56–46 |
| 6 | From-scratch 3000 | 2306 ± 68 | 67.9% | 137–52–51 |
| 7 | From-scratch 2000 | 2251 ± 68 | 63.5% | 127–51–62 |
| 8 | From-scratch 1000 | 2186 ± 69 | 58.5% | 115–51–74 |
| 9 | AlphaBeta d6 | 1772 ± 85 | 35.0% | 73–22–145 |
| 10 | AlphaBeta d4 | 1500 ± 98 | 24.0% | 43–29–168 |
| 11 | Tactical | 1307 ± 106 | 16.2% | 27–24–189 |
| 12 | OpenSpiel MCTS, 100/decision | 1110 ± 118 | 8.8% | 13–16–211 |
| 13 | Threat-block | 1062 ± 123 | 7.1% | 7–20–213 |

![Thirteen-entrant score matrix: row player's score against column player.](figures/championship-matrix-scratch-6000.png)

*Figure 7. Full round-robin score matrix of the 13-entrant championship. Each off-diagonal cell is the row player's score over 20 games against the column player. "Historical 6000" is the final checkpoint of the historical lineage; "Scratch N" are snapshots of the from-scratch run.*

![Pool-relative Elo of the from-scratch snapshots at iterations 1000–6000, with uttt.ai, the historical 6000, and AlphaBeta d6 as reference lines.](figures/elo-progression.png)

*Figure 8. Checkpoint progression within the from-scratch run, read from the same championship. Error bars are the saved 95% Elo intervals. All snapshots are rated in one pool with shared opponents, so their relative positions are comparable; their absolute values are not comparable with ratings from other championships.*

The final checkpoint is the only entrant with fewer than 20 losses. Its Elo interval (2415–2563) overlaps those of uttt.ai (up to 2454) and the historical 6000 (up to 2451) and of no other entrant. The pool favors the run's own lineage: five of the twelve opponents are its earlier snapshots, which were also its history-slot training opponents. Against those five, the candidate scores 74.0%, uttt.ai 60.5%, and the historical 6000 61.5%; against the five fixed bots the same three score 98.0%, 98.5%, and 99.5%. The roughly 105-point Elo lead therefore comes mostly from in-curriculum opponents, and the direct evidence of strength is the head-to-head results: 67.5% (52.5–82.5%) against the historical 6000 and 55% (35–75%) against uttt.ai.

Three patterns stand out:

1. **Monotone gains early, a plateau, then a late gain.** Elo rises from 2186 at iteration 1000 to 2306 at 3000. Iterations 3000, 4000, and 5000 lie within about 25 points of each other, well inside their intervals, and the matrix shows them trading roughly even results (47.5–55%). The largest step, about 168 points, comes between 5000 and 6000, when the learning rate fell from $7.9\times10^{-5}$ to $10^{-5}$. The two snapshots' direct match (62.5%, 47.5–77.5%) does not exclude a tie, and one run cannot show whether the final low-rate stretch caused that step or whether a comparable step would have followed at any rate.
2. **Head-to-head margin shrinks against later snapshots.** The candidate scores 77.5–85% against snapshots 1000–3000 and 62.5–70% against 4000 and 5000. This is the expected shape for a sequence of improving snapshots, but it is also what a pool of near-equal opponents produces, given the interval widths.
3. **The fixed baselines are saturated at this budget.** Every from-scratch snapshot from 2000 on scores at least 87.5% against AlphaBeta d6 and at least 95% against the four weaker bots. These opponents no longer discriminate between the run's checkpoints.

Against uttt.ai at 128 simulations, the candidate's 55% (6–10–4) is level within sampling error. The historical 6000 scored 50% against the same opponent in this pool and 55% in its own championship (Section 8.5), so neither 6000 checkpoint has a demonstrated advantage over uttt.ai. Both are higher than the 35% (iteration 4193) and 41% (iteration 4530) recorded earlier in the historical lineage, but under a different code version and conditions, and the intervals overlap.

### 8.4 Depth-10 AlphaBeta budget sweep

**Table 8. Depth-10 AlphaBeta (50-million-node cap) by learner simulation budget.** 20 games per budget, ten mirrored opening pairs, the same opening corpus for both checkpoints (seed 4242). Time per game includes both agents and orchestration.

| Learner simulations | From-scratch 6000: W–D–L | Score (95% interval) | s/game | Historical 6000: W–D–L | Score (95% interval) | s/game |
| ---: | --- | ---: | ---: | --- | ---: | ---: |
| 512 | 16–2–2 | 85.0% (72.5–95.0) | 6.2 | 11–5–4 | 67.5% (52.5–82.5) | 11.2 |
| 1,024 | 14–6–0 | 85.0% (77.5–92.5) | 7.0 | 16–4–0 | 90.0% (80.0–100) | 16.8 |
| 2,000 | 15–4–1 | 85.0% (75.0–95.0) | 8.9 | 16–4–0 | 90.0% (82.5–97.5) | 26.6 |

![Score against depth-10 AlphaBeta at three learner search budgets for the historical and from-scratch iteration-6000 checkpoints.](figures/d10-sweep-6000.png)

*Figure 9. Depth-10 sweeps for both 6000 checkpoints on identical openings. Error bars are 95% opening-pair bootstrap intervals. Fixed simulation and depth caps do not make this an equal-time comparison, and the timing columns were measured in separate sessions.*

At 512 simulations, the budget used in training and in the championships, the from-scratch checkpoint scores 85% against the historical checkpoint's 67.5%. The two intervals overlap only between 72.5% and 82.5%, and the point difference (17.5 points) matches the direction of the head-to-head result in Section 8.3. At 1,024 and 2,000 simulations the two checkpoints are indistinguishable: 85% versus 90% is a difference of one game in twenty.

The two networks respond differently to search budget. For the historical checkpoint, the saved paired comparison gives +22.5 points from 512 to 1,024 simulations (95% interval +7.5 to +40.0). For the from-scratch checkpoint the same comparison gives +0.0 (−12.5 to +15.0). Because the two sweeps share every opening, the checkpoints can also be compared pair by pair: the from-scratch checkpoint leads by 17.5 points at 512 simulations (95% interval +2.5 to +32.5) and trails by 5.0 points at 1,024 (−17.5 to +10.0) and 2,000 (−15.0 to 0.0). Evaluation itself is not deterministic, however. A 72-game depth-10 match of the historical checkpoint, run on another machine with CPU inference (on the `main` branch, used by the SuperZero paper), begins with the same ten opening pairs; on those twenty games the same checkpoint scored 75.0%, not 67.5%, with two of ten pairs changing result. Against that replay the paired lead at 512 simulations is 10.0 points (−7.5 to +27.5), and over all 72 games the historical checkpoint scored 78.5% (70.1–86.8%). A depth-10 advantage at the training budget is therefore suggestive, not established, and part of the historical checkpoint's apparent gain from more search may be evaluation variation. Whether an 85–90% ceiling reflects the opponent, the opening corpus, or the networks cannot be determined from 20 games per arm.

The in-training benchmark at iteration 1000 (9 wins, 6 draws, 5 losses; 60%) is not a point on the same curve as Table 8. It ran through the trainer's inline evaluator (`sttt.ai evaluate`), not `evaluation_suite.py`, against the pure-Python AlphaBeta implementation at the same depth and node cap, with Python search, seed-42 openings, leaf batch 64, and CUDA inference on a shared GPU; its games averaged 1,126 s against 6.2 s in the sweep. It cost 22,517 s of paused training, which is why the second segment disabled inline benchmarks and pinned snapshots for later evaluation instead. Its record is archived as [`evidence/scratch-iter1000-inline-benchmark.json`](evidence/scratch-iter1000-inline-benchmark.json).

### 8.5 Historical lineage

The previous version of this report evaluated the historical lineage at iterations 1806, 4193, and 4530. Its final checkpoint, iteration 6000, was later evaluated in a 7-entrant championship with the six fixed opponents and in the depth-10 sweep above. Table 9 condenses these results; the original figures are kept in Appendix A.

**Table 9. Candidate scores across the historical lineage and the from-scratch checkpoint.** Scores in percent; 20 games per cell unless marked.

| Opponent | Hist. 1806 | Hist. 4193 | Hist. 4530† | Hist. 6000 | From-scratch 6000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| AlphaBeta d6 | 80.0 | 95.0 | 91.0 | 95.0 | 90.0 |
| AlphaBeta d4 | 90.0 | 95.0 | 97.9 | 97.5 | 100.0 |
| Tactical | 97.5 | 95.0 | 99.3 | 100.0 | 100.0 |
| Threat-block | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| OpenSpiel MCTS | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| uttt.ai stage 2 | 27.5 | 35.0 | 41.0 | 55.0 | 55.0 |
| AlphaBeta d10, 512 simulations | 67.5 | 65.0 | 71.5 | 67.5 | 85.0 |

† Iteration 4530 was evaluated with 72 games per opponent, a different opening corpus (seed 17092026), and an eight-entrant roster in which AlphaBeta d10 was a championship entrant rather than a separate sweep, while training ran concurrently under reduced CPU priority. Iterations 1806 and 4193 were evaluated on CPU with native build `b90d928`, before the batched-search budget fix (`ba150bf`); the two 6000 columns use build `63a72ea`, which contains it. Only the two 6000 columns are directly comparable. The d10 row comes from the separate depth-10 match sets and sweeps (Table 8 for the last two columns); the other rows come from each checkpoint's own championship, and the last column repeats Table 6. A later rerun of the historical 6000 championship on a different machine, with AlphaBeta d10 as an eighth entrant, scored 57.5% against uttt.ai; it is the version cited in the SuperZero paper.

![Comparison of iterations 1806 and 4193 across championship opponents and the separate depth-10 AlphaBeta match set.](figures/checkpoint-comparison.png)

*Figure 10. Archived comparison of historical iterations 1806 and 4193 with 95% opening-pair intervals, unchanged from the previous report.*

![Seven-entrant score matrix from the historical iteration-6000 championship.](figures/championship-matrix-iter6000.png)

*Figure 11. Historical iteration-6000 championship, 420 games. The candidate ranks first by score (91.2%; 103–13–4) ahead of uttt.ai (90.4%; 102–13–5), with Bayesian Elo 2342 ± 169 against 2325 ± 168, a difference far inside either interval.*

Along the historical lineage, the score against uttt.ai rises from 27.5% to 55%, while the depth-10 score at 512 simulations stays between 65% and 71.5%. The from-scratch checkpoint matches the historical endpoint on uttt.ai and the weak baselines and exceeds it on depth-10 AlphaBeta at the training budget and in their direct match. Every historical result reported in the previous version is unchanged; the archived evidence is carried forward byte for byte (Section 10.3).

## 9. Discussion, limitations, and future experiments

The strongest supported conclusion is that the pipeline, run once from scratch with the corrected search, produced a checkpoint at least as strong as the end of the project's repeatedly resumed training history, and probably stronger. It beats the historical endpoint 67.5% head to head (52.5–82.5%); against depth-10 AlphaBeta at the training budget it scores 85% where two runs of the historical endpoint on the same openings scored 67.5% and 75.0%, which is suggestive but not established. Its first place in the 13-entrant pool rests mostly on games against its own earlier snapshots. On uttt.ai, the strongest external opponent, the two 6000 checkpoints are both level within sampling error. The historical lineage scheduled 102,400 games against the from-scratch run's 96,000, so the difference is not one of training length.

Why the from-scratch run did better is not established. Table 4 lists the confounded differences: bootstrap data and holdout, schedule shape and final learning rate (the historical schedule stopped at 4.5×10⁻⁵, the from-scratch run reached 10⁻⁵), worker count, full-run reanalysis, code fixes present from the start, and fewer mid-run changes (one resume with a recorded learning-rate re-plan and a worker change, against at least six segments). Any of them, or simply run-to-run variance, which a single seed per lineage cannot measure, could explain the gap.

The present study has the following limitations:

1. **One run per lineage.** No second seed exists for either lineage, so the size of seed-to-seed variation is unknown and may be comparable to the observed difference between the two endpoints.
2. **Small samples and evaluation noise.** Twenty games (ten opening pairs) per matchup give championship intervals 25–40 points wide and sweep intervals 15–30 points wide, and two runs of one checkpoint on the same openings changed two of ten pair results. The championship's ordering of snapshots 3000–5000 and the 5000-to-6000 step (direct match 62.5%, 47.5–77.5%) are within noise.
3. **Unequal compute.** Neural MCTS, rollout MCTS, and AlphaBeta have different costs, and equal simulation counts are not equal computation. The championship candidate ran on CUDA while other networks ran on CPU; this changes speed, not budget, but the reported times are not a fair speed comparison.
4. **Value-loss rise unexplained.** State-value MSE rose by about 60% over the last 2,500 iterations (0.23 to 0.37), and the historical lineage showed a similar rise during its reanalysis segment. Match results show no loss of strength, but without a fixed held-out position set the cause cannot be identified.
5. **Training overlap with evaluation families.** uttt.ai, OpenSpiel, AlphaBeta, and the run's own snapshots all appear in the curriculum. The results do not measure transfer to unseen opponent families.
6. **No controlled ablations.** We do not know the isolated contribution of reanalysis, Q regression, GroupNorm, residual depth, population quotas, proof propagation, subtree reuse, bootstrap size, or the learning-rate schedule.
7. **Provenance gaps.** The cause of the first segment's stop at iteration 1090 is unrecorded. The historical lineage's import segment (about 4194–4785) has no preserved metrics, and its early bootstrap lineage is not fully attested. Current code inspection is not proof of byte-identical historical execution.
8. **Depth is a cap.** AlphaBeta has both depth and node limits. Without per-move telemetry, a depth-10 configuration does not prove that every move completed a full depth-10 search.
9. **Scope.** This is one game variant with a fixed 81-action representation. Native state sizes and kernel benchmarks do not establish general-purpose or end-to-end speed superiority.

The game-level pretraining holdout, listed as a limitation in the previous version, is now implemented and was used by the from-scratch run.

The most useful next experiments follow from limitations 1, 2, and 6. Repeating the from-scratch recipe with two or three further seeds would show whether its advantage over the historical endpoint exceeds seed variance. Raising matchups between the strongest entrants to 50 or more opening pairs, held out from development, would separate them from noise. With those in place, single-factor ablations become informative: reanalysis on or off, one schedule versus a resumed one, and the bootstrap size. A fixed held-out position set scored at every pinned snapshot would settle limitation 4. Against uttt.ai, both simulation and wall-time budgets should be varied while keeping model versions and openings fixed.

## 10. Reproducibility and repository map

### 10.1 Rebuild the report figures

The report package contains the manuscript, PNG and editable SVG plots, normalized evidence, source hashes, a configuration file, and the image-generation record. The reusable renderer lives under `scripts/` in accordance with the repository's script policy.

```bash
# Reproduce charts and flowcharts solely from the bundled evidence.
python scripts/report_figures.py \
  --snapshot docs/report/evidence/snapshot.json \
  --output docs/report

# Refresh evidence from the paths selected in the configuration.
# Archived historical runs no longer exist locally, so their rows are carried
# forward from the existing snapshot ("archived_snapshot" in the config).
python scripts/report_figures.py \
  --config docs/report/report-config.json \
  --output docs/report
```

The renderer uses NumPy and Matplotlib, validates per-game totals against every saved matrix and rating table, checks that each opening pair has two games, and reproduces every saved sweep interval. It does not load checkpoint tensors, start games, or use the GPU. The methodology figure is separately persisted in `figures/methodology.png`; rebuilding measured charts does not regenerate it. Asset provenance is in [EVIDENCE.md](EVIDENCE.md) and [figure-prompts.md](figure-prompts.md).

### 10.2 Reproduce the from-scratch run

These commands start a **new experiment** with the same settings; they do not recover deleted checkpoints or guarantee identical results on a different software stack or GPU. The learning-rate reset reproduces the two-segment schedule actually used; a single uninterrupted run would instead pass one schedule ending at iteration 6000.

```bash
python -m sttt.ai generate-dataset \
  --output data/scratch-150k --games 150000 --workers 10 --seed 7

python -m sttt.ai pretrain \
  --dataset data/scratch-150k --output runs/scratch-pretrain \
  --arch unet --epochs 4 --max-positions 4000000 --device cuda --fp16

# First segment. Workers and schedule are reconstructed from its log. It was
# launched from a working tree just before 493a2ea, so its exact flags (iteration
# target and the inline depth-10 benchmark settings) were not recorded.
scripts/train.sh --checkpoint runs/scratch-pretrain/latest.pt \
  --output runs/scratch-online --workers 10 --lr-horizon 3000

# After stopping at iteration 1090, resume with the reached learning rate:
scripts/train.sh --checkpoint runs/scratch-online/latest.pt \
  --output runs/scratch-online-r2 --workers 16 \
  --iterations 4910 --max-iterations 6000 \
  --lr 7.111e-4 --lr-horizon 4910 --pin-every 1000 --eval-every 0 \
  -- --reset-lr-schedule

scripts/evaluate.sh --mode championship \
  --checkpoint runs/scratch-online-r2/model-6000.pt \
  --output runs/championship-r2-6000 --device cuda --backend cpp \
  --championship-opponents "cpp-alphabeta:6:50000000 cpp-alphabeta:4:50000000 \
    tactical threat-block openspiel-mcts:100 utttai:128 \
    runs/unet-pipeline-phase3c-reanalyse/model-6000.pt \
    runs/scratch-online/model-1000.pt runs/scratch-online-r2/model-2000.pt \
    runs/scratch-online-r2/model-3000.pt runs/scratch-online-r2/model-4000.pt \
    runs/scratch-online-r2/model-5000.pt"

scripts/evaluate.sh --mode sweep \
  --checkpoint runs/scratch-online-r2/model-6000.pt \
  --output runs/d10-sweep-r2-6000 --device cuda --backend cpp \
  --budgets "512 1024 2000" --opponent-depth 10 --opponent-nodes 50000000
```

The dataset generator's simulation budget (512), AlphaBeta share (0.5), and depths (4–6) are its defaults and are recorded in the dataset summary; the pretraining batch size (1,024) and game holdout fraction (0.02) are the pretrainer's defaults at revision `63a72ea`. The two sweep and championship commands use the default seed 4242. The historical 6000 checkpoint referenced above is tracked in the repository.

**Table 10. Where the implementation lives.**

| Concern | Source |
| --- | --- |
| Game rules and state transitions | [`sttt/env.py`](../../sttt/env.py) |
| Encoding, model factory, and loss | [`sttt/encoding.py`](../../sttt/encoding.py), [`sttt/learning.py`](../../sttt/learning.py) |
| Hierarchical network | [`sttt/unet.py`](../../sttt/unet.py) |
| Reference search and Q targets | [`sttt/search.py`](../../sttt/search.py) |
| Native state/search and bindings | [`cpp/`](../../cpp/), [`sttt/cpp_env.py`](../../sttt/cpp_env.py) |
| Worker pool and inference owner | [`sttt/selfplay.py`](../../sttt/selfplay.py) |
| Offline dataset generation/pretraining | [`sttt/bootstrap.py`](../../sttt/bootstrap.py) |
| Online training, replay, schedule, and checkpoints | [`sttt/ai.py`](../../sttt/ai.py), [`sttt/training_schedule.py`](../../sttt/training_schedule.py) |
| Loss-review reanalysis | [`sttt/reanalysis.py`](../../sttt/reanalysis.py) |
| Population definitions and augmentation | [`sttt/population.py`](../../sttt/population.py), [`configs/population/`](../../configs/population/) |
| Optional replay stratification | [`sttt/replay_sampling.py`](../../sttt/replay_sampling.py) |
| Opponents and external engine adapters | [`sttt/bots.py`](../../sttt/bots.py), [`sttt/utttai_wrapper.py`](../../sttt/utttai_wrapper.py) |
| Pairing, ratings, and evidence manifests | [`sttt/tournament.py`](../../sttt/tournament.py), [`sttt/evaluation.py`](../../sttt/evaluation.py) |
| Browser frontend and serving | [`sttt/web/`](../../sttt/web/), [`frontend/`](../../frontend/), [web guide](../web.md) |
| Generalized operational tools | [`scripts/`](../../scripts/) |
| Correctness and integration tests | [`tests/`](../../tests/), [test guide](../testing.md) |

### 10.3 Verification performed for this report

The figure renderer checks every championship matchup in the report against its raw game rows, compares row totals with the saved ratings, verifies two games per opening pair, and reproduces all eight saved sweep intervals (two archived and six new). For the two 6000 sweeps it confirms that every opening pair matches and bootstraps the paired per-pair differences reported in Section 8.4. It also checks that training segments within each run do not overlap. Rendering the archived historical figures from the carried-forward snapshot produces byte-identical PNG files to those in the previous version, apart from the two iteration-4530 figures, whose titles no longer carry "(new)". Local Markdown links and figure references were checked before handoff. These checks validate the reporting pipeline; they are not a new certification of the training or external-engine stack.

## 11. Conclusion

The repository implements a complete experimental pipeline for hierarchical neural search in Ultimate Tic-Tac-Toe: exact rules, compact native search, policy/value/Q learning, population game generation, loss-review reanalysis, resumable training, and paired evaluation. One run of the pipeline from scratch, with a game-level holdout and the corrected search, produced the highest-rated checkpoint in the only pool that contains both lineages' endpoints. That checkpoint wins its direct match against the historical lineage's endpoint, clearly beats the classical baselines, and remains level, not ahead, with the integrated uttt.ai. One seed cannot show that the recipe is reliable or which of its components matter. Multiple seeds, larger held-out opening sets, and single-factor ablations are the next steps to turn that ranking into a causal account.

## Declarations

**Data availability.** The numbers in this report can be recomputed from files in this repository. The championship game rows, matrices, ratings, and manifests are in [`evidence/`](evidence/), and both depth-10 sweeps include their per-game rows. Normalized training rows for the archived historical segments and the from-scratch run, including the from-scratch run's per-iteration stage times and reanalysis counts, are in [`evidence/snapshot.json`](evidence/snapshot.json) with source-file hashes; the dataset summary and the iteration-1000 benchmark record are archived beside it. Exceptions are the historical lineage's segment details after iteration 4193 (worker counts, learning rates, and value losses quoted in Sections 7.1 and 8.2), which come from its training log under `runs/unet-pipeline-phase3*/`, and the operator spot check in Section 6.2. Both iteration-6000 checkpoints are tracked in the repository (`runs/unet-pipeline-phase3c-reanalyse/model-6000.pt` and `runs/scratch-online-r2/model-6000.pt`), and the from-scratch one is also exported as `models/scratch-6000.onnx`, the network the browser frontend serves. The other from-scratch checkpoints and the full training logs are held in the local run directories named in Section 10.2 and are not committed because of their size. They are available from the authors on request.

**Ethics.** The study involves no human participants, personal data, or animals. External software is used under its published licenses, and the vendored uttt.ai code retains its Apache-2.0 license and provenance record.

**Author contributions (CRediT).** To be supplied by the project contributors before external submission. Roles to assign: conceptualization, software, investigation, formal analysis, data curation, visualization, writing (original draft), and writing (review and editing).

**Conflicts of interest.** To be declared by the authors before external submission.

**Funding.** To be declared by the authors before external submission. If the work received no specific funding, state that explicitly.

**Use of AI tools.** AI coding and writing assistants were used to implement parts of the repository tooling, operate and monitor the training and evaluation runs, extend the figure renderer, and draft and revise this manuscript. All reported numbers were produced by the repository's own scripts from saved artifacts and were checked against those artifacts. The authors are responsible for the content.

## Appendix A. Historical figures

These figures belong to the historical lineage and are unchanged from the previous version of this report, except that the iteration-4530 titles no longer carry a "(new)" label.

| Figure | Content |
| --- | --- |
| [pretraining-losses.png](figures/pretraining-losses.png) | Historical pretraining losses, ten epochs, position-level holdout |
| [training-dynamics.png](figures/training-dynamics.png) | Historical online loss, Q loss, iteration time, and inference batch size, iterations 187–4193 |
| [population-composition.png](figures/population-composition.png) | Historical population composition, iterations 187–4193 |
| [matchup-outcomes.png](figures/matchup-outcomes.png) | Iteration 4193 outcomes per opponent |
| [championship-matrix.png](figures/championship-matrix.png) | Iteration 4193 seven-entrant score matrix |
| [championship-matrix-iter4530.png](figures/championship-matrix-iter4530.png), [championship-ratings-iter4530.png](figures/championship-ratings-iter4530.png) | Iteration 4530 eight-entrant matrix and ratings |
| [championship-ratings-iter6000.png](figures/championship-ratings-iter6000.png) | Historical 6000 seven-entrant ratings |
| [championship-ratings-scratch-6000.png](figures/championship-ratings-scratch-6000.png) | Thirteen-entrant ratings (Table 7 in figure form) |

## References

1. Knuth, D. E., and Moore, R. W. (1975). *An analysis of alpha-beta pruning*. Artificial Intelligence, 6(4), 293–326. [Publisher](https://www.sciencedirect.com/science/article/pii/0004370275900193).
2. Kocsis, L., and Szepesvári, C. (2006). *Bandit Based Monte-Carlo Planning*. ECML, 282–293. [Paper](https://aima.cs.berkeley.edu/~russell/classes/cs294/s11/readings/Kocsis%2BSzepesvari:2006.pdf).
3. Silver, D., et al. (2017). *Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm*. arXiv:1712.01815. [Paper](https://arxiv.org/abs/1712.01815).
4. Schrittwieser, J., Hubert, T., Mandhane, A., Barekatain, M., Antonoglou, I., and Silver, D. (2021). *Online and Offline Reinforcement Learning by Planning with a Learned Model*. arXiv:2104.06294. [Paper](https://arxiv.org/abs/2104.06294).
5. Ronneberger, O., Fischer, P., and Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. arXiv:1505.04597. [Paper](https://arxiv.org/abs/1505.04597).
6. He, K., Zhang, X., Ren, S., and Sun, J. (2015). *Deep Residual Learning for Image Recognition*. arXiv:1512.03385. [Paper](https://arxiv.org/abs/1512.03385).
7. Wu, Y., and He, K. (2018). *Group Normalization*. arXiv:1803.08494. [Paper](https://arxiv.org/abs/1803.08494).
8. Waczynski, A. *uttt.ai: AlphaZero-like AI solution for playing Ultimate Tic-Tac-Toe in the browser*. [Repository](https://github.com/arnowaczynski/utttai); pinned local revision and model checksum in [PROVENANCE.md](../../engines/vendor/utttai/PROVENANCE.md).
9. Lanctot, M., et al. (2019). *OpenSpiel: A Framework for Reinforcement Learning in Games*. arXiv:1908.09453. [Paper](https://arxiv.org/abs/1908.09453).
10. Google DeepMind. *OpenSpiel documentation and source*. [Overview](https://openspiel.readthedocs.io/en/latest/intro.html), [Ultimate Tic-Tac-Toe implementation](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/games/ultimate_tic_tac_toe/ultimate_tic_tac_toe.cc), [MCTS implementation](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/algorithms/mcts.py).

External sources were consulted on 17 September 2026; reference 4 was checked on 6 October 2026. Dynamic upstream pages describe their own projects; exact local integration details are tied to the repository files and the preserved experiment evidence.
