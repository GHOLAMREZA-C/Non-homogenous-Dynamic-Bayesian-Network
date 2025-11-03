% Full implementation of the M_11 Bayesian model for mTOR data
% Includes data preprocessing, lambda computation, M_11 model, and trace plots
% Fixed matrix size error in COMPUTE_LOCAL_GRAPH_LOG_SCORE
% Updated log_Q1 to include priors and center at 0 for trace plots

function m11_full_implementation()

    % Load and preprocess mTOR data
    load('data_mTOR_1', 'data_mTOR_1'); % 11-by-10
    load('data_mTOR_2', 'data_mTOR_2'); % 11-by-10

    % Merge and standardize
    data = [data_mTOR_1, data_mTOR_2]; % 11-by-20
    data = zscore(data')'; % Standardize rows to mean 0, variance 1

    % Debug: Verify data preprocessing
    disp('Mean of data rows after z-scoring:');
    disp(mean(data, 2));
    disp('Variance of data rows after z-scoring:');
    disp(var(data, 0, 2));

    % Separate data
    data_mTOR_1 = data(:, 1:10);
    data_mTOR_2 = data(:, 11:20);

    % Shift data for time lag
    data_mTOR_1_res = data_mTOR_1(:, 2:end); % 11-by-9
    data_mTOR_1_cov = data_mTOR_1(:, 1:(end-1)); % 11-by-9
    data_mTOR_2_res = data_mTOR_2(:, 2:end); % 11-by-9
    data_mTOR_2_cov = data_mTOR_2(:, 1:(end-1)); % 11-by-9

    % Merge covariate and response data
    data_mTOR_cov = [data_mTOR_1_cov, data_mTOR_2_cov]; % 11-by-18
    data_mTOR_res = [data_mTOR_1_res, data_mTOR_2_res]; % 11-by-18

    % Debug: Verify data dimensions
    disp('Size of data_mTOR_res:');
    disp(size(data_mTOR_res));
    disp('Size of data_mTOR_cov:');
    disp(size(data_mTOR_cov));

    % Set hyperparameters
    [S, ~] = size(data_mTOR_res); % S = 11 responses
    alpha = 1 * (S + 2); % Wishart prior degrees of freedom
    V_Mat = (alpha - S - 1) * eye(S); % Wishart prior scale matrix
    n_iterations = 10000; % MCMC iterations
    n_rep = 10000; % Monte Carlo repetitions for lambda

    % Debug: Verify hyperparameters
    fprintf('alpha: %f\n', alpha);
    disp('V_Mat:');
    disp(V_Mat);

    % Compute lambda
    lambda = MONTE_CARLO_lambda(V_Mat, alpha, n_rep);
    fprintf('Computed lambda: %f\n', lambda);

    % Perform LOOCV
    OUT_11 = [];
    for i = 1:18
        fprintf('LOOCV iteration %d of 18\n', i);
        indices = 1:18;
        indices(i) = [];
        DY = data_mTOR_res(:, indices); % Training responses
        DX = data_mTOR_cov(:, indices); % Training covariates
        DY_tilde = data_mTOR_res(:, i); % Test response
        DX_tilde = data_mTOR_cov(:, i); % Test covariate

        [pred_prob_11, ~, ~] = M_11(V_Mat, alpha, lambda, DY, DX, n_iterations, DY_tilde, DX_tilde);
        OUT_11 = [OUT_11; pred_prob_11];
    end

    % Save LOOCV results
    save('OUT_11', 'OUT_11');

    % Generate trace plots
    H = 10; % Number of independent MCMC runs
    thin_factor = 10; % Thinning factor
    V = floor(n_iterations / thin_factor); % Total thinned samples: 10000 / 10 = 1000
    log_scores = zeros(H, V);
    static_edges = zeros(H, V);
    dynamic_edges = zeros(H, V);

    for h = 1:H
        fprintf('MCMC run %d of %d\n', h, H);
        [~, ~, ~, log_Q1, Q2, Q3] = M_11(V_Mat, alpha, lambda, data_mTOR_res, data_mTOR_cov, ...
            n_iterations, data_mTOR_res(:, 1), data_mTOR_cov(:, 1));
        % Store all samples (thinned, including pre-burn-in)
        thinned_indices = (thin_factor:thin_factor:n_iterations); % Iterations 10, 20, ..., 10000
        log_scores(h, :) = log_Q1(thinned_indices);
        static_edges(h, :) = Q2(thinned_indices);
        dynamic_edges(h, :) = Q3(thinned_indices);
    end

    % Plot trace plots with fixed sections as per Figure 2.7 caption
    sections = [100, 500, 1000, n_iterations]; % Fixed sections: 0.1k, 0.5k, 1k, 10k iterations
    section_labels = {'0.1k', '0.5k', '1k', '10k'}; % Labels adjusted for n_iterations = 10000
    sample_counts = floor(sections / thin_factor); % Thinned samples: 10, 50, 100, 1000
    disp('Sample counts for sections:');
    disp(sample_counts);
    figure;
    for s = 1:length(sections)
        samples_to_plot = sample_counts(s); % Number of thinned samples
        subplot(4, 3, (s-1)*3 + 1);
        for h = 1:H
            plot(1:samples_to_plot, log_scores(h, 1:samples_to_plot), 'LineWidth', 1);
            hold on;
        end
        title(['Log(Q_1^{(r)}) - First ' section_labels{s} ' iterations']);
        xlabel('Thinned Sample');
        ylabel('Log Posterior Score');
        xlim([1, samples_to_plot]);
        grid on;

        subplot(4, 3, (s-1)*3 + 2);
        for h = 1:H
            plot(1:samples_to_plot, static_edges(h, 1:samples_to_plot), 'LineWidth', 1);
            hold on;
        end
        title(['Q_2^{(r)} (Static Edges) - First ' section_labels{s} ' iterations']);
        xlabel('Thinned Sample');
        ylabel('Number of Static Edges');
        xlim([1, samples_to_plot]);
        grid on;

        subplot(4, 3, (s-1)*3 + 3);
        for h = 1:H
            plot(1:samples_to_plot, dynamic_edges(h, 1:samples_to_plot), 'LineWidth', 1);
            hold on;
        end
        title(['Q_3^{(r)} (Dynamic Edges) - First ' section_labels{s} ' iterations']);
        xlabel('Thinned Sample');
        ylabel('Number of Dynamic Edges');
        xlim([1, samples_to_plot]);
        grid on;
    end
    sgtitle('Trace Plot Diagnostics for mTOR Data');
    set(gcf, 'Position', [100, 100, 1200, 800]);
    exportgraphics(gcf, 'trace_plots_mTOR.png', 'Resolution', 300);
    hold off;
end

% M_11 function modified to include priors in log_Q1 and center trace plots
function [pred_prob_11, SCORES_11_1, SCORES_11_2, log_Q1, Q2, Q3] = M_11(...
    V_Mat, alpha, lambda, data_res, data_cov, n_iterations, data_res_tilde, data_cov_tilde)

    [S, T] = size(data_res);
    [N, ~] = size(data_cov);
    SCORES_11_1 = zeros(S, S);
    SCORES_11_2 = zeros(N, S);
    Counter = 0;
    pred_prob_11 = [];
    log_Q1 = zeros(1, n_iterations);
    Q2 = zeros(1, n_iterations);
    Q3 = zeros(1, n_iterations);

    GRAPH = zeros(S, S);
    ANCESTOR = expm(GRAPH) - eye(S);
    COV_SYS = zeros(N, S);
    BETA = zeros(S, 1);

    % Compute initial log_Q1 for centering
    [DATA] = MAKE_NEW_RESPONSES(data_res, data_cov, COV_SYS, BETA);
    [log_score_init] = COMPUTE_LOCAL_GRAPH_LOG_SCORE(DATA, GRAPH, 1, V_Mat, alpha);
    log_likelihood_init = COMPUTE_REGRESSION_LOG_SCORE(data_res, data_cov, eye(S), COV_SYS, lambda);
    log_prior_graph_init = -log(nchoosek(S*(S-1)/2, sum(sum(GRAPH))));
    log_prior_cov_init = sum(sum(COV_SYS)) * log(0.5) + (N*S - sum(sum(COV_SYS))) * log(0.5);
    log_Q1_init = log_likelihood_init + log_prior_graph_init + log_prior_cov_init;

    for i = 1:n_iterations
        % Sampling step 1: MH-move on graph
        fan_in = S-1;
        [GRAPH_CANDIDATE, op, nodes, n_neighbours_old] = neighbour_random(GRAPH, ANCESTOR, fan_in);
        ANCESTOR_CANDIDATE = update_ancestor_matrix(ANCESTOR, op, nodes(1), nodes(2), GRAPH_CANDIDATE);
        [n_neighbours_candidate] = n_neighbours(GRAPH_CANDIDATE, ANCESTOR_CANDIDATE, fan_in);
        [DATA] = MAKE_NEW_RESPONSES(data_res, data_cov, COV_SYS, BETA);
        [log_score_candidate] = COMPUTE_LOCAL_GRAPH_LOG_SCORE(DATA, GRAPH_CANDIDATE, nodes(2), V_Mat, alpha);
        [log_score_old] = COMPUTE_LOCAL_GRAPH_LOG_SCORE(DATA, GRAPH, nodes(2), V_Mat, alpha);
        if op == 'rev'
            log_score_candidate = log_score_candidate + COMPUTE_LOCAL_GRAPH_LOG_SCORE(DATA, GRAPH_CANDIDATE, nodes(1), V_Mat, alpha);
            log_score_old = log_score_old + COMPUTE_LOCAL_GRAPH_LOG_SCORE(DATA, GRAPH, nodes(1), V_Mat, alpha);
        end
        Accept_prob = exp(log_score_candidate - log_score_old) * (n_neighbours_old / n_neighbours_candidate);
        u = rand;
        if u <= Accept_prob
            GRAPH = GRAPH_CANDIDATE;
            ANCESTOR = ANCESTOR_CANDIDATE;
        end

        % Sampling step 2: Gibbs-move on covariance matrix
        SCALE_MAT = inv(inv(V_Mat) + DATA * DATA');
        W_FULL = wishrnd(SCALE_MAT, alpha + T);
        SIGMA_FULL = inv(W_FULL);
        [SIGMA] = EXTRACT_PRECISION_OF_DAG_NEW(SIGMA_FULL, GRAPH);
        SIGMA_inv = inv(SIGMA);

        % Sampling step 3: MH-move on covariates
        COV_SYS_CANDIDATE = COV_SYS;
        x = randi([1, N]);
        y = randi([1, S]);
        COV_SYS_CANDIDATE(x, y) = 1 - COV_SYS_CANDIDATE(x, y);
        [log_score_candidate] = COMPUTE_REGRESSION_LOG_SCORE(data_res, data_cov, SIGMA_inv, COV_SYS_CANDIDATE, lambda);
        [log_score_old] = COMPUTE_REGRESSION_LOG_SCORE(data_res, data_cov, SIGMA_inv, COV_SYS, lambda);
        Accept_prob = exp(log_score_candidate - log_score_old);
        u = rand;
        if u <= Accept_prob
            COV_SYS = COV_SYS_CANDIDATE;
        end

        % Sampling step 4: Gibbs-move on regression coefficients
        k = sum(sum(COV_SYS)) + S;
        DATA_covariates_extended = [ones(1, T); data_cov];
        COV_SYS_extended = [ones(1, S); COV_SYS];
        ind_all = [];
        for s = 1:S
            ind_all = [ind_all, find(COV_SYS_extended(:, s))'];
        end
        LARGE_MAT = DATA_covariates_extended(ind_all, :)';
        CELL_DATA = mat2cell(LARGE_MAT, ones(1, T), sum(COV_SYS_extended));
        SUM_X = zeros(k, k);
        SUM_Y = zeros(k, 1);
        for t = 1:T
            X_t = blkdiag(CELL_DATA{t, :});
            SUM_X = SUM_X + X_t' * SIGMA_inv * X_t;
            SUM_Y = SUM_Y + X_t' * SIGMA_inv * data_res(:, t);
        end
        inv_SIGMA_0 = (1/lambda) * eye(k);
        R = chol(inv_SIGMA_0 + SUM_X);
        R_inv = R \ eye(k);
        BETA_COV = R_inv * R_inv';
        BETA_MEAN = BETA_COV * SUM_Y;
        BETA = mvnrnd(BETA_MEAN, (BETA_COV + BETA_COV')/2)';

        % Compute diagnostics
        [OUT] = dag_to_cpdag(GRAPH);
        [ind1_c] = find(OUT == 2); % Compelled (static) edges
        [ind1_r] = find(OUT == 3); % Reversible (dynamic) edges
        Q2(i) = length(ind1_c);
        Q3(i) = length(ind1_r);
        % Compute full log posterior
        log_likelihood = COMPUTE_REGRESSION_LOG_SCORE(data_res, data_cov, SIGMA_inv, COV_SYS, lambda);
        log_prior_graph = -log(nchoosek(S*(S-1)/2, sum(sum(GRAPH))));
        log_prior_cov = sum(sum(COV_SYS)) * log(0.5) + (N*S - sum(sum(COV_SYS))) * log(0.5);
        log_Q1(i) = log_likelihood + log_prior_graph + log_prior_cov - log_Q1_init;
        % Debug print
        if mod(i, 1000) == 0
            fprintf('Iteration %d: log_Q1 = %f, log_likelihood = %f, log_prior_graph = %f, log_prior_cov = %f, Q2 = %f, Q3 = %f\n', ...
                i, log_Q1(i), log_likelihood, log_prior_graph, log_prior_cov, Q2(i), Q3(i));
        end

        % After burn-in (50%)
        if i > (n_iterations / 2)
            DAG1 = zeros(S, S);
            DAG2 = zeros(S, S);
            DAG1(ind1_c) = 1;
            DAG2(ind1_r) = 1;
            SCORES_11_1 = SCORES_11_1 + DAG1 + DAG2 + DAG2';
            SCORES_11_2 = SCORES_11_2 + COV_SYS;
            Counter = Counter + 1;
            pred_prob_new = COMPUTE_PRED_PROBABILITY(data_res_tilde, data_cov_tilde, SIGMA, BETA, COV_SYS);
            pred_prob_11 = [pred_prob_11, pred_prob_new];
        end
    end

    SCORES_11_1 = SCORES_11_1 / Counter;
    SCORES_11_2 = SCORES_11_2 / Counter;
end

% Monte Carlo lambda computation
function [lambda] = MONTE_CARLO_lambda(V_Mat, alpha, n_rep)
    [S, ~] = size(V_Mat);
    SCALE_MAT = inv(V_Mat);
    DAG = zeros(S, S);
    for i = 1:S
        for j = 1:S
            if i < j
                DAG(i, j) = 1;
            end
        end
    end
    indices = find(DAG);
    [order_DAG] = topological_sort(DAG);
    OUT = [];
    for j = 1:n_rep
        W = wishrnd(SCALE_MAT, alpha);
        SIGMA = inv(W);
        V_VEC = zeros(S, 1);
        B_MAT = zeros(S, S);
        for i = 1:S
            parents_i = find(DAG(:, i));
            if ~isempty(parents_i)
                SIGMA_parents = SIGMA(parents_i, parents_i);
                R = chol(SIGMA_parents);
                R_inv = R \ eye(length(parents_i));
                SIGMA_parents_inv = R_inv * R_inv';
                B_MAT(parents_i, i) = (SIGMA(i, parents_i) * SIGMA_parents_inv)';
                V_VEC(i, 1) = SIGMA(i, i) - SIGMA(i, parents_i) * SIGMA_parents_inv * SIGMA(parents_i, i);
            else
                V_VEC(i, 1) = SIGMA(i, i);
            end
        end
        B_MAT = B_MAT(order_DAG, order_DAG);
        values = B_MAT(indices);
        ind = randperm(S);
        OUT = [OUT; values(ind)];
    end
    lambda = var(OUT);
end

% Helper functions
function [pred_probability] = COMPUTE_PRED_PROBABILITY(DATA_responses2, DATA_covariates2, SIGMA, BETA, COV_SYS)
    [S, T] = size(DATA_responses2);
    pred_probability = 0;
    for t = 1:T
        MU_VEC = zeros(S, 1);
        index_start = 1;
        for s = 1:S
            covariates_s = find(COV_SYS(:, s));
            index_end = index_start + length(covariates_s);
            MU_VEC(s, 1) = [1; DATA_covariates2(covariates_s, t)]' * BETA(index_start:index_end);
            index_start = index_end + 1;
        end
        pred_probability = pred_probability + log_Gaussian_pdf(DATA_responses2(:, t), MU_VEC, SIGMA);
    end
end

function log_p = log_Gaussian_pdf(y, mu, Sig)
    [n_Sig, ~] = size(Sig);
    R = chol(Sig);
    R_inv = R \ eye(n_Sig);
    Sig_inv = R_inv * R_inv';
    log_det_sig = 2 * sum(log(diag(R)));
    log_p = -length(y)/2 * log(2*pi) - 1/2 * log_det_sig - 1/2 * (y-mu)' * Sig_inv * (y-mu);
end

function [log_score] = COMPUTE_REGRESSION_LOG_SCORE(DATA_responses, DATA_covariates, SIGMA_inv, COV_SYS, lambda)
    [S, T] = size(DATA_responses);
    [N, ~] = size(DATA_covariates);
    RESPONSE_VEC = reshape(DATA_responses, S*T, 1);
    MU_VEC = zeros(S*T, 1);
    DATA_covariates_extended = [ones(1, T); DATA_covariates];
    COV_SYS_extended = [ones(1, S); COV_SYS];
    k = sum(sum(COV_SYS)) + S;
    ind_all = [];
    for s = 1:S
        ind_all = [ind_all, find(COV_SYS_extended(:, s))'];
    end
    n_k = length(ind_all);
    LARGE_MAT = DATA_covariates_extended(ind_all, :)';
    CELL_DATA = mat2cell(LARGE_MAT, ones(1, T), sum(COV_SYS_extended));
    for t = 1:T
        X_NEW{t} = blkdiag(CELL_DATA{t, :});
        SIGMA_inv_X_NEW{t, 1} = SIGMA_inv * X_NEW{t};
        X_NEW_SIGMA_inv{1, t} = X_NEW{t}' * SIGMA_inv;
    end
    SIGMA_inv_X_NEW = (RESPONSE_VEC - MU_VEC)' * cell2mat(SIGMA_inv_X_NEW);
    X_NEW_SIGMA_inv = cell2mat(X_NEW_SIGMA_inv) * (RESPONSE_VEC - MU_VEC);
    SIGMA_0_inv = (1/lambda) * eye(n_k);
    X_LARGE_BLOCK_MAT_X_2 = zeros(k, k);
    for t = 1:T
        X_LARGE_BLOCK_MAT_X_2 = X_LARGE_BLOCK_MAT_X_2 + X_NEW{t}' * SIGMA_inv * X_NEW{t};
    end
    MAT = SIGMA_0_inv + X_LARGE_BLOCK_MAT_X_2;
    [n_Sig, ~] = size(MAT);
    R = chol(MAT);
    R_inv = R \ eye(n_Sig);
    INVERSE_MAT = R_inv * R_inv';
    log_det = log(det(INVERSE_MAT)) + (T * log(det(SIGMA_inv)) + S * log(1)) + log(det(MAT - X_LARGE_BLOCK_MAT_X_2));
    SUM = 0;
    for t = 1:T
        SUM = SUM + DATA_responses(:, t)' * SIGMA_inv * DATA_responses(:, t);
    end
    log_score = -length(RESPONSE_VEC)/2 * log(2*pi) + 0.5 * log_det - 0.5 * SUM + 0.5 * SIGMA_inv_X_NEW * INVERSE_MAT * X_NEW_SIGMA_inv;
end

function [SIGMA_NEW] = EXTRACT_PRECISION_OF_DAG_NEW(SIGMA, DAG)
    n = length(SIGMA);
    V_VEC = zeros(n, 1);
    B_MAT = zeros(n, n);
    for i = 1:n
        parents_i = find(DAG(:, i));
        if ~isempty(parents_i)
            SIGMA_parents = SIGMA(parents_i, parents_i);
            R = chol(SIGMA_parents);
            R_inv = R \ eye(length(parents_i));
            SIGMA_parents_inv = R_inv * R_inv';
            B_MAT(parents_i, i) = (SIGMA(i, parents_i) * SIGMA_parents_inv)';
            V_VEC(i, 1) = SIGMA(i, i) - SIGMA(i, parents_i) * SIGMA_parents_inv * SIGMA(parents_i, i);
        else
            V_VEC(i, 1) = SIGMA(i, i);
        end
    end
    [order_DAG] = topological_sort(DAG);
    [~, indicis] = sort(order_DAG);
    V_VEC = V_VEC(order_DAG);
    B_MAT = B_MAT(order_DAG, order_DAG);
    [W] = COMPUTE_PRECISION_MATRIX_NEW(V_VEC, B_MAT);
    W = W(indicis, indicis);
    R = chol(W);
    R_inv = R \ eye(n);
    SIGMA_NEW = R_inv * R_inv';
end

function [W] = COMPUTE_PRECISION_MATRIX_NEW(V_VEC, B_MAT)
    n = length(V_VEC);
    W = 1/V_VEC(1);
    for i = 1:(n-1)
        W = W + (B_MAT(1:i, i+1) * B_MAT(1:i, i+1)') / V_VEC(i+1);
        new_vec = (-1) * B_MAT(1:i, i+1) / V_VEC(i+1);
        W = [[W, new_vec]; [new_vec', 1/V_VEC(i+1)]];
    end
end

function [DATA_responses_NEW] = MAKE_NEW_RESPONSES(DATA_responses, DATA_covariates, COV_SYS, BETA)
    [S, T] = size(DATA_responses);
    [N, ~] = size(DATA_covariates);
    DATA_responses_NEW = zeros(S, T);
    index_start = 1;
    for s = 1:S
        covariates_s = find(COV_SYS(:, s));
        index_end = index_start + length(covariates_s);
        for t = 1:T
            DATA_responses_NEW(s, t) = DATA_responses(s, t) - [1; DATA_covariates(covariates_s, t)]' * BETA(index_start:index_end);
        end
        index_start = index_end + 1;
    end
end

function [log_score] = COMPUTE_LOCAL_GRAPH_LOG_SCORE(DATA, GRAPH, s_node, V_Mat, alpha)
    [S, T] = size(DATA);
    parents_of_node = find(GRAPH(:, s_node));
    GRAPH(s_node, s_node) = 1;
    parents_and_node = find(GRAPH(:, s_node));
    T_0 = inv(V_Mat);
    T_m = T_0 + DATA * DATA';
    [log_score_1] = Gauss_Score_complete(S, length(parents_and_node), T, alpha, T_0(parents_and_node, parents_and_node), T_m(parents_and_node, parents_and_node));
    [log_score_2] = Gauss_Score_complete(S, length(parents_of_node), T, alpha, T_0(parents_of_node, parents_of_node), T_m(parents_of_node, parents_of_node));
    log_score = log_score_1 - log_score_2;
end

function [log_score] = Gauss_Score_complete(S, n_nodes_in_sub, n_obs, alpha, T_0_sub, T_m_sub)
    if n_nodes_in_sub == 0
        log_score = 0;
    else
        sum_1 = ((-1) * n_nodes_in_sub * n_obs / 2) * log(pi);
        sum_2 = ((alpha - S + n_nodes_in_sub) / 2) * log(det(T_0_sub)) + (-1) * (alpha + n_obs - S + n_nodes_in_sub) / 2 * log(det(T_m_sub));
        sum_3 = logmvgamma(alpha + n_obs - S + n_nodes_in_sub, n_nodes_in_sub) - logmvgamma(alpha - S + n_nodes_in_sub, n_nodes_in_sub);
        log_score = sum_1 + sum_2 + sum_3;
    end
end

function y = logmvgamma(x, d)
    s = size(x);
    x = reshape(x, 1, prod(s));
    x = bsxfun(@plus, repmat(x, d, 1), (1 - (1:d)') / 2);
    y = d * (d-1) / 4 * log(pi) + sum(gammaln(x), 1);
    y = reshape(y, s);
end

function [Nachbar, op, nodes, graph_neighbours] = neighbour_random(G0, A, fan)
    n_nodes = length(G0);
    SS = sum(G0);
    SS = (SS >= fan);
    SS = find(SS);
    [I, J] = find(G0);
    E = length(I);
    L = max(0, G0 - (G0' * A)');
    L(SS, :) = 0;
    [IL, JL] = find(L);
    EL = length(IL);
    Gbar = ~G0;
    self_loops = repmat(0, 1, n_nodes);
    diags = 1:n_nodes+1:n_nodes^2;
    Gbar(diags) = self_loops;
    GbarL = Gbar - A;
    GbarL(:, SS) = 0;
    [IbarL, JbarL] = find(GbarL);
    EbarL = length(IbarL);
    graph_neighbours = E + EL + EbarL;
    Probs = [E, EL, EbarL] / graph_neighbours;
    R = rand(1);
    cumprob = cumsum(Probs(:));
    cumprob = cumprob(1:end-1);
    Zufall = sum(R > cumprob) + 1;
    Gkopie = G0(:);
    if Zufall == 1
        op = 'del';
        Auswahl = randi(E, 1, 1);
        x = I(Auswahl);
        y = J(Auswahl);
        ndx = subv2ind([n_nodes n_nodes], [x y]);
        Gkopie(ndx) = 0;
        Nachbar = reshape(Gkopie, [n_nodes n_nodes]);
    elseif Zufall == 2
        op = 'rev';
        Auswahl = randi(EL, 1, 1);
        x = IL(Auswahl);
        y = JL(Auswahl);
        ndx = subv2ind([n_nodes n_nodes], [x y]);
        rev_ndx = subv2ind([n_nodes n_nodes], [y x]);
        Gkopie(ndx) = 0;
        Gkopie(rev_ndx) = 1;
        Nachbar = reshape(Gkopie, [n_nodes n_nodes]);
    else
        op = 'add';
        Auswahl = randi(EbarL, 1, 1);
        x = IbarL(Auswahl);
        y = JbarL(Auswahl);
        ndx = subv2ind([n_nodes n_nodes], [x y]);
        Gkopie(ndx) = 1;
        Nachbar = reshape(Gkopie, [n_nodes n_nodes]);
    end
    nodes = [x y];
end

function A = update_ancestor_matrix(A, op, i, j, Nachbar)
    switch op
        case 'add'
            A = do_addition(A, i, j, Nachbar);
        case 'del'
            A = do_removal(A, i, j, Nachbar);
        case 'rev'
            A = do_removal(A, i, j, Nachbar);
            A = do_addition(A, j, i, Nachbar);
    end
end

function A = do_addition(A, i, j, GRAPH_NEW)
    A(j, i) = 1;
    all_ancestors_i = find(A(i, :));
    if ~isempty(all_ancestors_i)
        A(j, all_ancestors_i) = 1;
    end
    all_ancestors_j = find(A(j, :));
    all_descendents_j = find(A(:, j));
    if ~isempty(all_ancestors_j)
        for k = all_descendents_j(:)'
            A(k, all_ancestors_j) = 1;
        end
    end
end

function A = do_removal(A, i, j, GRAPH_NEW)
    descendents_of_j = find(A(:, j));
    order = topological_sort(GRAPH_NEW);
    [~, perm] = sort(order);
    descendents_of_j_sorted = perm(descendents_of_j);
    [~, perm] = sort(descendents_of_j_sorted);
    descendents_of_j = descendents_of_j(perm);
    A = update_row(A, j, GRAPH_NEW);
    for k = descendents_of_j(:)'
        A = update_row(A, k, GRAPH_NEW);
    end
end

function A = update_row(A, j, GRAPH_NEW)
    A(j, :) = 0;
    ps = find(GRAPH_NEW(:, j))';
    if ~isempty(ps)
        A(j, ps) = 1;
    end
    for k = ps(:)'
        ancestors_of_k = find(A(k, :));
        if ~isempty(ancestors_of_k)
            A(j, ancestors_of_k) = 1;
        end
    end
end

function order = topological_sort(dag)
    n = length(dag);
    indeg = zeros(1, n);
    zero_indeg = [];
    for i = 1:n
        indeg(i) = length(find(dag(:, i)));
        if indeg(i) == 0
            zero_indeg = [i zero_indeg];
        end
    end
    t = 1;
    order = zeros(1, n);
    while ~isempty(zero_indeg)
        v = zero_indeg(1);
        zero_indeg = zero_indeg(2:end);
        order(t) = v;
        t = t + 1;
        cs = find(dag(v, :));
        for j = 1:length(cs)
            c = cs(j);
            indeg(c) = indeg(c) - 1;
            if indeg(c) == 0
                zero_indeg = [c zero_indeg];
            end
        end
    end
end

function ndx = subv2ind(siz, subv)
    [ncases, ndims] = size(subv);
    if all(siz == 2)
        twos = pow2(0:ndims-1);
        ndx = ((subv-1) * twos(:)) + 1;
    else
        cp = [1 cumprod(siz(1:end-1))]';
        ndx = (subv-1) * cp + 1;
    end
end

function [graph_neighbours] = n_neighbours(G0, A, fan)
    n_nodes = length(G0);
    SS = sum(G0);
    SS = (SS >= fan);
    SS = find(SS);
    [I, J] = find(G0);
    E = length(I);
    L = max(0, G0 - (G0' * A)');
    L(SS, :) = 0;
    [IL, JL] = find(L);
    EL = length(IL);
    Gbar = ~G0;
    self_loops = repmat(0, 1, n_nodes);
    diags = 1:n_nodes+1:n_nodes^2;
    Gbar(diags) = self_loops;
    GbarL = Gbar - A;
    GbarL(:, SS) = 0;
    [IbarL, JbarL] = find(GbarL);
    EbarL = length(IbarL);
    graph_neighbours = E + EL + EbarL;
end

function [dagx] = dag_to_cpdag(dagx)
    order = topological_sort(dagx);
    [nx, ny] = size(dagx);
    [I, J] = find(dagx);
    e = 1;
    for y = 1:ny
        for x = nx:-1:1
            if dagx(order(x), order(y)) == 1
                I(e) = order(x);
                J(e) = order(y);
                e = e + 1;
            end
        end
    end
    for e = 1:length(I)
        if dagx(I(e), J(e)) == 1
            cont = true;
            for w = 1:nx
                if dagx(w, I(e)) == 2
                    if dagx(w, J(e)) ~= 0
                        dagx(w, J(e)) = 2;
                    else
                        for ww = 1:nx
                            if dagx(ww, J(e)) ~= 0
                                dagx(ww, J(e)) = 2;
                            end
                        end
                        w = nx;
                        cont = false;
                    end
                end
            end
            if cont
                exists = false;
                for z = 1:nx
                    if dagx(z, J(e)) ~= 0 && z ~= I(e) && dagx(z, I(e)) == 0
                        exists = true;
                        for ww = 1:nx
                            if dagx(ww, J(e)) == 1
                                dagx(ww, J(e)) = 2;
                            end
                        end
                    end
                end
                if ~exists
                    for ww = 1:nx
                        if dagx(ww, J(e)) == 1
                            dagx(ww, J(e)) = 3;
                        end
                    end
                end
            end
        end
    end
end