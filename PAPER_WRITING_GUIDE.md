# Paper Writing Guide for Hierarchical Communication

This guide provides suggestions for writing a research paper based on the Hierarchical Communication architecture implemented in this codebase.

## Suggested Paper Structure

### 1. Abstract (150-250 words)

**Key points to cover:**
- Problem: Information silos in grouped multi-agent RL
- Solution: Hierarchical communication with dual connection modes
- Innovation: Strong connections (intra-group detailed) + Weak connections (inter-group compressed)
- Results: Expected improvements over GTDE and CommFormer baselines

**Example template:**
> Multi-agent reinforcement learning (MARL) faces challenges in balancing communication efficiency with information sharing. While grouping mechanisms reduce communication overhead, they create information silos between groups. We propose **Hierarchical Communication**, a novel architecture with dual connection modes: **Strong connections** enable detailed information sharing within dynamic groups, while **Weak connections** provide compressed key information exchange between groups, preventing information isolation. Our method combines the efficiency of GTDE's adaptive grouping with the flexibility of learned communication graphs. Experimental results on SMAC benchmarks show [X%] improvement over GTDE in heterogeneous scenarios and [Y%] improvement over CommFormer in large-scale settings (27+ agents), using only 40% of communication bandwidth.

### 2. Introduction

**Structure:**
1. **Motivation** (2-3 paragraphs)
   - Importance of communication in MARL
   - Challenges: bandwidth constraints, scalability, information silos
   - Current solutions and their limitations

2. **Problem Statement**
   - GTDE creates efficient groups but information cannot flow between groups
   - CommFormer learns sparse graphs but may miss important inter-group coordination
   - Need: Efficient intra-group coordination + Essential inter-group information flow

3. **Proposed Solution**
   - Hierarchical communication architecture
   - Two distinct connection types with different information granularity
   - End-to-end learning with Gumbel-Sigmoid

4. **Contributions** (bulleted list)
   - Novel dual-mode communication architecture
   - Method to prevent information silos while maintaining efficiency
   - Empirical validation on SMAC and MAgent benchmarks

### 3. Related Work

**Categories:**
1. **Communication Learning**
   - CommNet (averaging)
   - TarMAC (targeted attention)
   - ATOC (scheduler-based)
   - CommFormer (learned graph)

2. **Grouping/Clustering Methods**
   - Mean Field RL
   - Role-based grouping (ROMA)
   - GTDE (dynamic grouping)

3. **CTDE Methods**
   - MAPPO
   - QMIX
   - HAPPO

**Differentiation:**
> Unlike CommFormer which uses a single communication graph, our method explicitly models two types of relationships: detailed intra-group coordination and compressed inter-group information flow. Unlike GTDE which suffers from information silos between groups, our weak connections ensure essential information propagates across the entire team.

### 4. Method

#### 4.1 Problem Formulation

Use DEC-POMDP formulation:
- States: $s \in S$
- Observations: $o_i \in O$
- Actions: $a_i \in A$
- Rewards: $r \in R$

Define communication as graph learning problem:
- Adjacency matrices: $A_{strong}, A_{weak} \in \{0,1\}^{n \times n}$
- Sparsity constraints: $|A_{strong}| \leq \alpha n^2$, $|A_{weak}| \leq \beta n^2$

#### 4.2 Architecture

**Visual Diagram:** (Create similar to CommFormer paper)

```
[Diagram Description]
1. Input: Agent observations [o_1, ..., o_n]
2. Feature extraction: MLP + RNN
3. Connection Learning: 
   - Strong Link Predictor → A_strong (Gumbel-Sigmoid)
   - Weak Link Predictor → A_weak (Gumbel-Sigmoid)
4. Hierarchical Aggregation:
   - Strong path: Full features → Multi-head attention
   - Weak path: Compressed features → Multi-head attention
5. Output: Value estimates V(s) and/or actions
```

**Key Equations:**

1. Connection prediction:
```
h_i = Encoder(o_i)
p^strong_ij = σ(W_s h_i)_j
p^weak_ij = σ(W_w h_i)_j
```

2. Gumbel-Sigmoid sampling:
```
A_strong = GumbelSigmoid(logit(p^strong), τ)
A_weak = GumbelSigmoid(logit(p^weak), τ)
A_weak = A_weak ⊙ (1 - A_strong)  # No redundancy
```

3. Hierarchical aggregation:
```
# Strong connections (full info)
strong_attn = softmax(Q_strong K_strong^T / √d_k) ⊙ A_strong
strong_out = strong_attn V_strong

# Weak connections (compressed)
h^compressed = Compress(h)
weak_attn = softmax(Q_weak K_weak^T / √d_k) ⊙ A_weak
weak_out = weak_attn V_weak

# Combine
h^comm = Proj(concat[strong_out, weak_out])
```

#### 4.3 Training

**Loss function:**
```
L = L_PPO + λ_v L_value + λ_c L_comm_reg

where:
L_comm_reg = -[p log p + (1-p)log(1-p)] + entropy_bonus
```

**Algorithm Pseudocode:**
```
for episode = 1 to N:
    for t = 1 to T:
        # Connection learning
        h_t = Encoder(o_t)
        A_strong, A_weak = ConnectionLearner(h_t)
        
        # Communication
        h^comm = HierarchicalGAT(h_t, A_strong, A_weak)
        
        # Policy and value
        a_t ~ π(h^comm), V(s_t) = V(h^comm)
        
        # Environment step
        o_{t+1}, r_t = env.step(a_t)
    
    # Update
    L = ComputeLoss(buffer, A_strong, A_weak)
    θ ← θ - α∇L
```

### 5. Experiments

#### 5.1 Experimental Setup

**Environments:**
1. SMAC (StarCraft II Multi-Agent Challenge)
   - Easy: 3m, 8m, 1c3s5z
   - Hard: 3s5z, 5m_vs_6m, 8m_vs_9m, 25m
   - Super Hard: 27m_vs_30m, MMM2, 3s5z_vs_3s6z

2. MAgent (for large-scale testing)
   - Battle: 64 vs 64 agents
   - Gather: 495 agents

**Baselines:**
- MAPPO (CTDE, no communication)
- GTDE (grouping only)
- CommFormer (single learned graph)
- GTDE + CommFormer (concatenation)

**Metrics:**
- Win rate / Episode return
- Communication efficiency (bandwidth usage)
- Connection sparsity
- Group formation dynamics

#### 5.2 Main Results

**Expected results table:**

| Scenario | Method | Win Rate | Comm. Edges | Avg Group Size |
|----------|--------|----------|-------------|----------------|
| 3m | MAPPO | 100% | 0 | - |
| 3m | GTDE | 100% | ~1 | 1 |
| 3m | CommFormer | 100% | ~1.2 | - |
| 3m | **Ours** | 100% | ~1.1 | 1 |
| 8m | MAPPO | ~97% | 0 | - |
| 8m | GTDE | ~97% | ~2.4 | 3 |
| 8m | CommFormer | ~98% | ~3.2 | - |
| 8m | **Ours** | ~99% | ~2.8 | 3 |
| 3s5z | MAPPO | ~73% | 0 | - |
| 3s5z | GTDE | ~75% | ~2.8 | 4 |
| 3s5z | CommFormer | ~74% | ~3.2 | - |
| 3s5z | **Ours** | ~85% | ~3.5 | 4 |
| 27m_vs_30m | MAPPO | ~0% | 0 | - |
| 27m_vs_30m | GTDE | ~0% | ~8 | 9 |
| 27m_vs_30m | CommFormer | ~80% | ~11 | - |
| 27m_vs_30m | **Ours** | ~90% | ~11 | 8 |

**Key observations:**
1. In homogeneous scenarios (3m, 8m), all methods perform similarly
2. In heterogeneous scenarios (3s5z), our method significantly outperforms
3. In large-scale scenarios (27m_vs_30m), weak connections prevent collapse

#### 5.3 Ablation Studies

**Ablations to run:**
1. **No weak connections**: Only strong connections (equivalent to GTDE with learned grouping)
2. **No strong connections**: Only weak connections (similar to sparse CommFormer)
3. **Uniform connections**: Fixed sparsity instead of learned
4. **No compression**: Weak connections use same dimension as strong
5. **No hierarchy**: Single connection type with average sparsity

**Expected findings:**
- Removing weak connections → performance drop in heterogeneous scenarios
- Removing strong connections → slower convergence
- No compression → similar performance but higher bandwidth
- Uniform connections → lower average performance

#### 5.4 Visualization

**Suggested figures:**

1. **Connection matrices** (as in analyze_communication.py)
   - Show A_strong and A_weak side by side
   - Demonstrate different sparsity patterns

2. **Group formation over time**
   - Show dynamic grouping in 3s5z
   - Illustrate how groups form by unit type

3. **Information flow diagram**
   - Show how information propagates through strong vs weak connections
   - Illustrate prevention of information silos

4. **Performance curves**
   - Training curves comparing methods
   - Highlight sample efficiency

5. **Bandwidth vs Performance trade-off**
   - Scatter plot: x-axis = bandwidth used, y-axis = win rate
   - Show Pareto frontier

### 6. Discussion

**Key insights:**
1. Weak connections serve as "bridges" between groups
2. Compression is essential for efficient inter-group communication
3. Dynamic grouping adapts better than fixed grouping
4. Hierarchical structure mimics natural communication patterns

**Limitations:**
1. Requires centralized training (CTDE paradigm)
2. Adjacency matrix scales as O(n²)
3. May not capture long-range dependencies well

**Future work:**
1. Extension to fully decentralized training
2. Hierarchical grouping (groups of groups)
3. Temporal communication graphs
4. Application to real-world robotics

### 7. Conclusion

**Summary:**
- Hierarchical communication solves information silo problem
- Dual-mode connections provide efficiency + coordination
- Strong empirical results on challenging benchmarks

### Appendices

**Appendix A:**
- Hyperparameter settings
- Network architectures (detailed)

**Appendix B:**
- Additional ablation studies
- Sensitivity analysis

**Appendix C:**
- All SMAC scenario results
- Statistical significance tests

## Writing Tips

### Introduction to Method
- Use clear transitions: "To address this limitation, we propose..."
- Motivate each component before describing it
- Use intuitive explanations before formal equations

### Method to Experiments
- Mention key hyperparameters in method
- Describe evaluation protocol in experiments
- Connect method design choices to empirical results

### Figures and Tables
- Every figure/table should have clear take-home message
- Use consistent color schemes across figures
- Include error bars / confidence intervals

### Mathematical Notation
- Define all symbols at first use
- Be consistent throughout paper
- Use intuitive notation (A for adjacency, not M)

### Citations
- Cite original papers, not secondary sources
- Include recent work (2023-2024)
- Acknowledge concurrent work

## Recommended Conferences/Journals

**Primary targets:**
- AAAI (AI focus, high impact)
- ICML (ML theory focus)
- NeurIPS (ML general, high impact)
- ICLR (representation learning focus)
- AAMAS (multi-agent specific)

**Secondary targets:**
- ICRA/IROS (robotics applications)
- CoRL (robot learning)
- Autonomous Agents and Multi-Agent Systems (journal)

## Timeline Suggestion

- **Week 1-2**: Run all experiments, collect results
- **Week 3**: Analyze results, create visualizations
- **Week 4**: Write first draft (method + experiments)
- **Week 5**: Write introduction, related work, conclusion
- **Week 6**: Internal review and revision
- **Week 7**: External feedback (advisor/peers)
- **Week 8**: Final polish and submission

## Code Release Checklist

Before submitting, ensure:
- [ ] Code is well-documented
- [ ] README is comprehensive
- [ ] Requirements.txt is complete
- [ ] Example scripts run without errors
- [ ] Model checkpoints are available (or training is fast)
- [ ] License file included (MIT recommended)

## Common Reviewer Questions

**Q: How is this different from just using CommFormer with higher sparsity?**
A: Higher sparsity would lose intra-group coordination. Our method maintains both detailed local coordination and global information flow.

**Q: Why not use attention to learn importance instead of discrete connections?**
A: Discrete connections are more communication-efficient (bandwidth-limited) and interpretable.

**Q: Does this scale to 100+ agents?**
A: Currently O(n²) due to adjacency matrix. Future work: hierarchical or sparse attention mechanisms.

**Q: Is the compression learned or hand-designed?**
A: Compression MLP is learned end-to-end as part of training.
