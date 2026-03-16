# Proof: Correctness of the REINFORCE Gradient Estimator for Logit-Bias Policy Optimization

## Setup

Let \( \mathcal{V} = \{1, \dots, V\} \) be the vocabulary. Let \( \delta \in \mathbb{R}^V \) be a learnable bias vector. Given a frozen language model with logit function \( z(h_t) \in \mathbb{R}^V \) at history \( h_t \), define the biased policy:

\[
\pi_\delta(a \mid h_t) = \frac{\exp(z_a(h_t) + \delta_a)}{\sum_{a'=1}^{V} \exp(z_{a'}(h_t) + \delta_{a'})}
\]

where \( z_a(h_t) \) denotes the \( a \)-th component of the base model's logit vector at history \( h_t \).

Given a prompt \( x \), the policy generates a sequence \( y = (y_1, \dots, y_T) \) with:

\[
\pi_\delta(y \mid x) = \prod_{t=1}^{T} \pi_\delta(y_t \mid h_t)
\]

where \( h_t = (x, y_1, \dots, y_{t-1}) \).

The objective is:

\[
J(\delta) = \mathbb{E}_{y \sim \pi_\delta(\cdot \mid x)}\bigl[R(y)\bigr] = \sum_{y} \pi_\delta(y \mid x)\, R(y)
\]

where \( R(y) \in \mathbb{R} \) is the reward for sequence \( y \). We seek \( \nabla_\delta J(\delta) \).

## Theorem

\[
\nabla_\delta J(\delta) = \mathbb{E}_{y \sim \pi_\delta(\cdot \mid x)}\!\left[R(y) \sum_{t=1}^{T} \bigl(e_{y_t} - \pi_\delta(\cdot \mid h_t)\bigr)\right]
\]

where \( e_{y_t} \in \mathbb{R}^V \) is the standard basis vector with a 1 in component \( y_t \) and 0 elsewhere, and \( \pi_\delta(\cdot \mid h_t) \in \mathbb{R}^V \) is the vector of probabilities \( (\pi_\delta(1 \mid h_t), \dots, \pi_\delta(V \mid h_t)) \).

## Proof

### Step 1: Log-derivative trick

By the standard policy gradient identity:

\[
\nabla_\delta J(\delta) = \sum_{y} \nabla_\delta \pi_\delta(y \mid x)\, R(y) = \sum_{y} \pi_\delta(y \mid x)\, \nabla_\delta \log \pi_\delta(y \mid x)\, R(y)
\]

The second equality uses \( \nabla_\delta \pi_\delta(y \mid x) = \pi_\delta(y \mid x) \nabla_\delta \log \pi_\delta(y \mid x) \), which holds wherever \( \pi_\delta(y \mid x) > 0 \). This is satisfied since the softmax is strictly positive for all finite logits.

Therefore:

\[
\nabla_\delta J(\delta) = \mathbb{E}_{y \sim \pi_\delta(\cdot \mid x)}\!\bigl[R(y)\, \nabla_\delta \log \pi_\delta(y \mid x)\bigr] \tag{1}
\]

### Step 2: Factoring the log-probability

Since \( \pi_\delta(y \mid x) = \prod_{t=1}^{T} \pi_\delta(y_t \mid h_t) \):

\[
\log \pi_\delta(y \mid x) = \sum_{t=1}^{T} \log \pi_\delta(y_t \mid h_t)
\]

Hence:

\[
\nabla_\delta \log \pi_\delta(y \mid x) = \sum_{t=1}^{T} \nabla_\delta \log \pi_\delta(y_t \mid h_t) \tag{2}
\]

### Step 3: Gradient of the log-softmax with respect to the bias

Fix a time step \( t \) and history \( h_t \). Define:

\[
\ell_a = z_a(h_t) + \delta_a, \qquad Z = \sum_{a'=1}^{V} \exp(\ell_{a'})
\]

Then:

\[
\log \pi_\delta(y_t \mid h_t) = \ell_{y_t} - \log Z
\]

We compute \( \frac{\partial}{\partial \delta_a} \log \pi_\delta(y_t \mid h_t) \) for each \( a \in \mathcal{V} \).

Since \( z_a(h_t) \) comes from the frozen model and does not depend on \( \delta \), we have \( \frac{\partial \ell_a}{\partial \delta_b} = \mathbb{1}[a = b] \). Therefore:

\[
\frac{\partial \ell_{y_t}}{\partial \delta_a} = \mathbb{1}[a = y_t]
\]

For the normalizer:

\[
\frac{\partial \log Z}{\partial \delta_a} = \frac{1}{Z} \frac{\partial Z}{\partial \delta_a} = \frac{1}{Z} \exp(\ell_a) = \pi_\delta(a \mid h_t)
\]

Combining:

\[
\frac{\partial}{\partial \delta_a} \log \pi_\delta(y_t \mid h_t) = \mathbb{1}[a = y_t] - \pi_\delta(a \mid h_t)
\]

In vector form:

\[
\nabla_\delta \log \pi_\delta(y_t \mid h_t) = e_{y_t} - \pi_\delta(\cdot \mid h_t) \tag{3}
\]

### Step 4: Combining

Substituting (3) into (2) and then into (1):

\[
\nabla_\delta J(\delta) = \mathbb{E}_{y \sim \pi_\delta(\cdot \mid x)}\!\left[R(y) \sum_{t=1}^{T} \bigl(e_{y_t} - \pi_\delta(\cdot \mid h_t)\bigr)\right] \qquad \blacksquare
\]

## Monte Carlo Estimator

Given \( B \) prompts \( \{x_i\}_{i=1}^{B} \) and \( N \) trajectories \( \{y^{(i,m)}\}_{m=1}^{N} \) sampled from \( \pi_\delta(\cdot \mid x_i) \) for each prompt, the estimator:

\[
\widehat{\nabla_\delta J} = \frac{1}{BN} \sum_{i=1}^{B} \sum_{m=1}^{N} R(y^{(i,m)}) \sum_{t=1}^{T_{i,m}} \bigl(e_{y_t^{(i,m)}} - \pi_\delta(\cdot \mid h_t^{(i,m)})\bigr)
\]

is an unbiased estimator of \( \nabla_\delta J(\delta) \).

**Proof.** Each inner term \( R(y^{(i,m)}) \sum_t (e_{y_t^{(i,m)}} - \pi_\delta(\cdot \mid h_t^{(i,m)})) \) is an i.i.d. sample of the random variable whose expectation equals \( \nabla_\delta J(\delta) \) by the theorem above. The average of \( BN \) such i.i.d. samples has expectation \( \nabla_\delta J(\delta) \). \( \blacksquare \)

## Correspondence to Code

The update implemented in `reinforce_deltas.py` is:

```
grad_accum += traj.reward * (e_yt - p_t)     # for each token t in each trajectory
grad_accum /= (B * N_traj)                    # average
delta += lr * grad_accum                       # gradient ascent
```

This is exactly the update \( \delta \leftarrow \delta + \eta \cdot \widehat{\nabla_\delta J} \), where \( \eta \) is the learning rate.
