---
semester: fall-2026
lecture_number: "22"
slot: course-2
slot_order: 2
role: course_material
role_label: Course materials
tab_title: Core explanation II
assignee: rpomeara7
issue: 79
---

## Lecture 22, Part II: Value iteration and convergence

These notes cover the second half of Lecture 22 (slides 14–22): value iteration, the Bellman optimality equation, asynchronous dynamic programming, and the contraction argument for convergence. Policy evaluation and policy iteration are in Core explanation I.

## Notation

- $$\mathcal{S}$$, $$\mathcal{A}$$: the state set and the action set
- $$n = \lvert \mathcal{S} \rvert$$, $$m = \lvert \mathcal{A} \rvert$$: the number of states and the number of actions
- $$\mathcal{R}(s,a)$$: the expected immediate reward for action $$a$$ in state $$s$$
- $$\mathcal{P}(s,a,s')$$: the probability of arriving in $$s'$$ after action $$a$$ in state $$s$$
- $$\gamma$$: the discount factor
- $$V^\pi(s)$$, $$Q^\pi(s,a)$$: the value of a state, and of a state-action pair, under policy $$\pi$$
- $$V^\ast(s)$$, $$Q^\ast(s,a)$$: the corresponding optimal values
- $$\mathcal{R}^\pi$$, $$\mathcal{P}^\pi$$: the reward vector and transition matrix induced by policy $$\pi$$

## 1. The idea behind value iteration

Policy iteration alternates two steps: evaluating a fixed policy and improving it. Core explanation I identifies the cost of that design: policy evaluation is expensive, and in the gridworld a greedy policy was already optimal after two evaluation sweeps. Much of the remaining evaluation work produced no policy improvement.

Value iteration operates on the values directly. Suppose somebody gives you the optimal values $$V^\ast(s')$$ of every state reachable in one step from $$s$$. You can then choose an action by comparing its immediate reward and its discounted expected future value:

$$
V^\ast(s) = \max_{a \in \mathcal{A}}
\left[
\mathcal{R}(s,a) +
\gamma \sum_{s' \in \mathcal{S}} \mathcal{P}(s,a,s')V^\ast(s')
\right].
$$

The best score is the value of $$s$$, and an action achieving it is optimal.

## 2. The Bellman optimality equation

The equation above is the Bellman optimality equation. It can also be written using state-action values:

$$
\begin{aligned}
V^\ast(s)
&= \max_{a \in \mathcal{A}} Q^\ast(s,a), \\
Q^\ast(s,a)
&= \mathcal{R}(s,a) +
\gamma \sum_{s' \in \mathcal{S}} \mathcal{P}(s,a,s')V^\ast(s').
\end{aligned}
$$

Compare this with the Bellman expectation equation:

$$
V^\pi(s) = \sum_a \pi(a \mid s)Q^\pi(s,a).
$$

The expectation equation averages over actions using policy weights. The optimality equation takes the maximum. Replacing that weighted average with a maximum turns a policy evaluation update into a value iteration update.

For a fixed policy, the weights $$\pi(a \mid s)$$ are constants, so the expectation equation is linear in $$V^\pi$$. For a discounted problem, the system

$$
V^\pi = \mathcal{R}^\pi + \gamma \mathcal{P}^\pi V^\pi
$$

has a direct solution. The maximum makes the optimality equation nonlinear, so the same matrix-inverse approach does not generally apply. Value iteration solves it through repeated updates.

Many reinforcement learning algorithms use Bellman equations. Policy iteration and value iteration compute expected updates from a known model $$\mathcal{P}$$. Q-learning and SARSA instead use sampled transitions from experience.

## 3. The value iteration algorithm

Turn the optimality equation into an assignment. A sweep updates every non-terminal state once.

1. Initialize $$V_0(s)$$ and set $$k=0$$. Hold terminal states at their prescribed values.
2. For each non-terminal state, evaluate the maximum in Section 1 using $$V_k$$ in place of $$V^\ast$$, and store the result in $$V_{k+1}(s)$$.
3. Measure the largest change, $$\delta_k = \max_s \lvert V_{k+1}(s)-V_k(s) \rvert$$.
4. If $$\delta_k$$ is below the tolerance, keep $$V_{k+1}$$ as the final values. Otherwise increment $$k$$ and repeat from step 2.
5. Extract a greedy policy from the final values, as described in Section 3.2.

In matrix form, the sweep is

$$
V_{k+1}
= \max_{a \in \mathcal{A}}
\left[
\mathcal{R}(\cdot,a) +
\gamma \mathcal{P}(\cdot,a,\cdot)V_k
\right],
$$

where the maximum acts componentwise: each state selects its own best action.

- **Synchronous updates:** Every update reads $$V_k$$ and writes to a separate array $$V_{k+1}$$. New values do not affect other updates during the same sweep.
- **Arbitrary initialization for discounted problems:** When $$0 \le \gamma < 1$$, convergence does not depend on the starting estimates, as explained in Section 6.

### 3.1 Worked example: the 4×4 gridworld

The grid follows these rules:

- The top-left and bottom-right cells are terminal and keep the value 0.
- Every action from a non-terminal cell earns a reward of $$-1$$.
- Actions move up, down, left or right.
- An action that would leave the grid keeps the agent in place.
- There is no discounting: $$\gamma = 1$$.

This undiscounted example converges through the distance-to-terminal pattern below, rather than the contraction argument in Section 6.

Each table gives $$V_k$$ over the grid. Terminal entries are bold.

**Initialization: $$V_0$$**

Start from zero everywhere.

| | col 1 | col 2 | col 3 | col 4 |
|---|---|---|---|---|
| **row 1** | **0** | 0 | 0 | 0 |
| **row 2** | 0 | 0 | 0 | 0 |
| **row 3** | 0 | 0 | 0 | 0 |
| **row 4** | 0 | 0 | 0 | **0** |

**After one sweep: $$V_1$$**

Every action from a non-terminal cell earns $$-1$$ and reads a successor value of 0. Every action therefore scores $$-1$$.

| | col 1 | col 2 | col 3 | col 4 |
|---|---|---|---|---|
| **row 1** | **0** | -1 | -1 | -1 |
| **row 2** | -1 | -1 | -1 | -1 |
| **row 3** | -1 | -1 | -1 | -1 |
| **row 4** | -1 | -1 | -1 | **0** |

**After two sweeps: $$V_2$$**

A cell next to a terminal has a best successor value of 0, so its value stays at $$-1$$. Every other cell has a best successor value of $$-1$$ and drops to $$-2$$.

| | col 1 | col 2 | col 3 | col 4 |
|---|---|---|---|---|
| **row 1** | **0** | -1 | -2 | -2 |
| **row 2** | -1 | -2 | -2 | -2 |
| **row 3** | -2 | -2 | -2 | -1 |
| **row 4** | -2 | -2 | -1 | **0** |

**After three sweeps: $$V_3$$**

The remaining cells reach their optimal values.

| | col 1 | col 2 | col 3 | col 4 |
|---|---|---|---|---|
| **row 1** | **0** | -1 | -2 | -3 |
| **row 2** | -1 | -2 | -3 | -2 |
| **row 3** | -2 | -3 | -2 | -1 |
| **row 4** | -3 | -2 | -1 | **0** |

**The pattern**

Let $$d(s)$$ be the smallest number of moves from $$s$$ to a terminal. Then

$$
V_k(s) = -\min\bigl(d(s),k\bigr),
\qquad
V^\ast(s) = -d(s).
$$

Each sweep makes another ring of states exact. After sweep $$k$$, states with $$d(s) \le k$$ hold their optimal values. More distant states still hold the optimistic estimate $$-k$$.

The largest distance is 3, so $$V_3 = V^\ast$$. Every later sweep leaves the values unchanged. A stopping rule based on observing no change would detect convergence on the following sweep.

Policy evaluation of the random policy converges to more negative values because random actions can wander before reaching a terminal. Value iteration finds the value of acting optimally.

### 3.2 Extracting a policy from the values

Choose actions greedily with respect to the final values. With exact optimal values,

$$
\pi^\ast(s) \in \arg\max_{a \in \mathcal{A}}
\left[
\mathcal{R}(s,a) +
\gamma \sum_{s' \in \mathcal{S}} \mathcal{P}(s,a,s')V^\ast(s')
\right].
$$

In the gridworld, a greedy action reduces the distance to a terminal by one. Following such actions gives a shortest path. Ties are common, and any tied action is optimal.

When stopping at a numerical tolerance, substitute the final estimates for $$V^\ast$$ to obtain a greedy policy. No explicit policy needs to be stored during the value updates.

### 3.3 Stopping rule for discounted problems

Measure the largest change across one sweep:

$$
\delta_k := \lVert V_{k+1}-V_k \rVert_\infty.
$$

For $$0 \le \gamma < 1$$, the maximum absolute error in $$V_{k+1}$$ is at most $$\gamma\delta_k/(1-\gamma)$$. The factor $$\gamma/(1-\gamma)$$ grows sharply as $$\gamma$$ approaches 1. Section 6.4 derives this bound.

## 4. Comparing policy evaluation, policy iteration, and value iteration

| Problem | Bellman equation used | Algorithm |
|---|---|---|
| Evaluation: how good is a given policy? | Bellman expectation equation | Policy evaluation |
| Control: find a best policy | Bellman expectation equation plus greedy policy improvement | Policy iteration |
| Control: find a best policy | Bellman optimality equation | Value iteration |

The expectation equation evaluates a fixed policy. Policy iteration adds a separate improvement step to obtain control. Value iteration incorporates improvement into the value update through the maximum.

Sutton and Barto describe both control algorithms through generalized policy iteration, in which evaluation and improvement interact. Policy iteration evaluates to convergence before improving the policy. Value iteration corresponds to truncating evaluation to one sweep between improvements. Intermediate methods can perform several evaluation sweeps per improvement.

### 4.1 Computational cost per sweep

For a dense transition model, the cost of value iteration depends on the value representation and implementation:

| Value representation | Work per sweep | Main computation |
|---|---|---|
| State values $$V(s)$$ | $$O(mn^2)$$ | Score $$m$$ actions at each of $$n$$ states, summing over $$n$$ successors |
| State-action values $$Q(s,a)$$, direct implementation | $$O(m^2n^2)$$ | Recompute an action maximum for each successor of each state-action pair |
| State-action values $$Q(s,a)$$, cached maxima | $$O(mn^2)$$ | Compute each successor's action maximum once and reuse it |

For the cached version, first compute

$$
V(s') = \max_{a'} Q(s',a')
$$

for every state, at a cost of $$O(mn)$$. Each of the $$mn$$ state-action pairs then requires a sum over $$n$$ successors, giving $$O(mn^2)$$ overall.

These are costs per sweep. Total work also depends on the number of sweeps, which Section 6.4 relates to the discount factor and desired accuracy.

Enumerating all deterministic policies would examine $$m^n$$ possibilities. Dynamic programming avoids that explicit enumeration by updating shared value estimates.

## 5. Asynchronous dynamic programming

Synchronous updates require two value arrays and delay the use of new values until the next sweep. Full sweeps can also be impractical: Sutton and Barto describe backgammon as having more than $$10^{20}$$ states. At a million updates per second, one sweep would take more than $$10^{14}$$ seconds.

Asynchronous dynamic programming updates states individually using the newest available values. It can change both the update order and where computation is concentrated.

### 5.1 Three asynchronous update strategies

The three strategies differ in which states they update and in what order.

#### In-place dynamic programming

Keep one value array and overwrite $$V(s)$$ as soon as it is computed. States visited later in the sweep read the updated values.

This halves value-array storage and can reduce the number of sweeps because information travels within a sweep. The order of states affects the sequence of estimates.

#### Prioritized sweeping

Use each state's Bellman error—the magnitude of its proposed update—to assign priority:

$$
\left|
\max_{a \in \mathcal{A}}
\left[
\mathcal{R}(s,a) +
\gamma \sum_{s' \in \mathcal{S}} \mathcal{P}(s,a,s')V(s')
\right] -
V(s)
\right|.
$$

Keep states in a priority queue, with the largest errors first. When a state's value changes, reconsider the priorities of its predecessors—the states that can lead into it.

Maintaining predecessor information and priorities requires extra bookkeeping.

#### Real-time dynamic programming

As an agent interacts with the environment, apply Bellman updates to visited states using the model. This concentrates work on the part of the state space the agent reaches.

States that are never visited may receive no updates, so convergence of every state's value requires sufficient coverage.

**Convergence condition.** For a finite discounted problem, asynchronous Bellman optimality updates using current values converge to $$V^\ast$$ if every state is updated infinitely often. The update order can substantially affect the speed.

## 6. Why value iteration converges when $$\gamma < 1$$

For a finite discounted problem, the Bellman optimality update shrinks the distance between value estimates. Repeated updates therefore approach a unique fixed point.

### 6.1 The contraction mapping theorem

Let $$(\mathcal{X},d)$$ be a complete metric space, and let $$T:\mathcal{X}\to\mathcal{X}$$ satisfy

$$
d\bigl(T(x),T(y)\bigr)
\le \gamma d(x,y)
\quad \text{for all }x,y\in\mathcal{X},
$$

for a fixed $$\gamma\in[0,1)$$.

The Banach fixed-point theorem gives three conclusions:

1. $$T$$ has exactly one fixed point.
2. Repeated application converges to that fixed point from any starting value.
3. Each update reduces the distance to the fixed point to at most $$\gamma$$ times the previous distance.

Completeness means that every Cauchy sequence has its limit inside the space. For a finite state set, value functions belong to $$\mathbb{R}^n$$, which is complete under the infinity norm:

$$
\lVert U-V \rVert_\infty := \max_i |U_i-V_i|.
$$

This norm measures the largest difference at any state. Applied to value iteration, the theorem justifies a unique solution, arbitrary initialization, and a convergence rate controlled by $$\gamma$$.

### 6.2 Policy evaluation is a contraction

Define the policy evaluation operator:

$$
T^\pi(V) := \mathcal{R}^\pi+\gamma\mathcal{P}^\pi V.
$$

For any value functions $$U$$ and $$V$$,

$$
\begin{aligned}
\lVert T^\pi(U)-T^\pi(V) \rVert_\infty
&= \lVert \gamma\mathcal{P}^\pi U - \gamma\mathcal{P}^\pi V \rVert_\infty \\
&= \gamma\lVert \mathcal{P}^\pi(U-V) \rVert_\infty \\
&\le \gamma\lVert \mathcal{P}^\pi \rVert_\infty \lVert U-V \rVert_\infty \\
&\le \gamma\lVert U-V \rVert_\infty.
\end{aligned}
$$

The rewards cancel because the same vector $$\mathcal{R}^\pi$$ appears in both updates.

The induced matrix infinity norm is the largest absolute row sum. A full transition matrix has non-negative entries and each row sums to 1, so its norm is 1. If terminal states are omitted, the remaining row sums can be smaller.

### 6.3 Value iteration is a contraction

Define the optimality operator:

$$
T^\ast(V) :=
\max_{a\in\mathcal{A}}
\left[
\mathcal{R}(\cdot,a)
+\gamma\mathcal{P}(\cdot,a,\cdot)V
\right].
$$

The lecture leaves the contraction proof as an exercise. Try it before reading further; the key is the following inequality about maxima.

**Lemma about maxima**

For real-valued functions $$f$$ and $$g$$ on a finite set $$\mathcal{A}$$,

$$
\left|\max_a f(a)-\max_a g(a)\right|
\le \max_a |f(a)-g(a)|.
$$

Let $$a_f$$ maximize $$f$$. Then

$$
\begin{aligned}
\max_a f(a)-\max_a g(a)
&= f(a_f)-\max_a g(a) \\
&\le f(a_f)-g(a_f) \\
&\le \max_a |f(a)-g(a)|.
\end{aligned}
$$

Exchanging $$f$$ and $$g$$ bounds the difference in the opposite direction, giving the absolute-value inequality.

**Applying the lemma**

Fix a state $$s$$ and define

$$
\begin{aligned}
f(a)
&= \mathcal{R}(s,a)
+\gamma\sum_{s'}\mathcal{P}(s,a,s')U(s'), \\
g(a)
&= \mathcal{R}(s,a)
+\gamma\sum_{s'}\mathcal{P}(s,a,s')V(s').
\end{aligned}
$$

Then

$$
\begin{aligned}
|T^\ast(U)(s)-T^\ast(V)(s)|
&\le \max_a |f(a)-g(a)| \\
&= \gamma\max_a
\left|
\sum_{s'}\mathcal{P}(s,a,s')
\bigl(U(s')-V(s')\bigr)
\right| \\
&\le \gamma\max_a
\sum_{s'}\mathcal{P}(s,a,s')
|U(s')-V(s')| \\
&\le \gamma\max_a
\sum_{s'}\mathcal{P}(s,a,s')
\lVert U-V \rVert_\infty \\
&= \gamma\lVert U-V \rVert_\infty.
\end{aligned}
$$

The rewards cancel, and the final equality uses
$$\sum_{s'}\mathcal{P}(s,a,s')=1$$.

Taking the maximum over states gives

$$
\lVert T^\ast(U)-T^\ast(V) \rVert_\infty
\le \gamma\lVert U-V \rVert_\infty.
$$

For $$\gamma<1$$, the operator is a contraction with unique fixed point $$V^\ast$$, and value iteration converges to it from any initial value vector.

### 6.4 Convergence speed and the stopping-error bound

**How the discount factor affects convergence speed**

Applying the contraction bound $$k$$ times gives

$$
\lVert V_k-V^\ast \rVert_\infty
\le \gamma^k\lVert V_0-V^\ast \rVert_\infty.
$$

The error bound shrinks geometrically, also called linear convergence. For $$0<\gamma<1$$ and initial error greater than $$\varepsilon$$, a sufficient number of sweeps is

$$
k \ge
\frac{
\log\left(\lVert V_0-V^\ast \rVert_\infty/\varepsilon\right)
}{
\log(1/\gamma)
},
$$

rounded up to an integer.

| $$\gamma$$ | $$\gamma^{10}$$ | Sweeps per tenfold reduction in the error bound |
|---|---|---|
| 0.5 | 0.001 | 3.3 |
| 0.9 | 0.349 | 21.9 |
| 0.99 | 0.904 | 229.1 |
| 0.999 | 0.990 | 2301.4 |

The middle column gives the multiplier after ten sweeps. The last column is $$\log 10/\log(1/\gamma)$$. As $$\gamma$$ approaches 1, the bound requires more sweeps for the same error reduction.

**Deriving the stopping-error bound**

The initial error is generally unknown. A practical stopping test instead uses the observable difference between successive iterates.

Because $$V^\ast=T^\ast(V^\ast)$$,

$$
\begin{aligned}
\lVert V_{k+1}-V^\ast \rVert_\infty
&\le \gamma\lVert V_k-V^\ast \rVert_\infty \\
&\le \gamma\left(
\lVert V_k-V_{k+1} \rVert_\infty
+\lVert V_{k+1}-V^\ast \rVert_\infty
\right).
\end{aligned}
$$

Rearranging gives the stopping-error bound:

$$
\lVert V_{k+1}-V^\ast \rVert_\infty
\le
\frac{\gamma}{1-\gamma}
\lVert V_{k+1}-V_k \rVert_\infty.
$$

## References

- K. Wang, [*Policy Iteration and Value Iteration*](/Gatech-CSE6740/assets/semesters/fall-2026/lectures/22/lecture-22.pdf), CSE/ISyE 6740 Computational Data Analysis, Lecture 22, Georgia Tech, November 18, 2026, slides 14–22.
- R. S. Sutton and A. G. Barto, [*Reinforcement Learning: An Introduction*](http://incompleteideas.net/book/the-book-2nd.html), 2nd edition, MIT Press, 2018.


AI assistance: Claude assisted in formatting and checks for the equations, the claims, and the references. The content was written and verified by the contributor. 
