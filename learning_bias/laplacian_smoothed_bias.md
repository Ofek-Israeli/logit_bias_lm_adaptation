Algorithm: Laplacian-Smoothed Bias from IPW Token-Incidence Matrix M

Inputs:
    M              # N x |V| inverse-propensity-weighted token-incidence matrix
    v              # N-vector, where v_n = exp(reward_n)
    tau            # reward temperature
    eps            # small log floor, e.g. 1e-8
    lambda         # Laplacian smoothing strength
    c              # |V|-vector of confidence weights, e.g. token counts or column degrees, make it single   select menu, for now two options, 1 for all, or $c_y=\sqrt{N(y)}$, $N(y):=\sum_{n=1}^N \sum_{p=1}^P \mathbf{1}\left\{y_{t_p^{(n)}}^{(n)}=y\right\}$
    top_r          # optional: keep only top_r token-neighbors per token

Output:
    delta_smooth   # |V|-vector of final logit biases


Step 1: Compute raw IPS soft-value estimate

    z = v^(1/tau) M

    # z[y] = Z_hat[y]


Step 2: Convert to raw log-bias target

    for each token y:
        delta_raw[y] = log(eps + z[y])

    Center delta_raw:
        delta_raw = delta_raw - mean(delta_raw)


Step 3: Build token-token similarity graph from M

    W = M^T M

    # W[y, y'] is large when tokens y and y' receive mass from similar rollouts.

    Symmetrize:
        W = (W + W^T) / 2


Step 4: Build token Laplacian

    for each token y:
        D[y, y] = sum over y' of W[y, y']

    L = D - W


Step 5: Solve Laplacian smoothing problem

    Solve:

        delta_smooth
        =
        argmin_delta
            sum_y c[y] * (delta[y] - delta_raw[y])^2
            +
            lambda * delta^T L delta

    This is equivalent to solving the linear system:

        (C + lambda L) delta_smooth = C delta_raw

    where:

        C = diag(c)


Step 6: Center final bias

    delta_smooth = delta_smooth - mean(delta_smooth)
