function results = run_models_2(yeast, true_adj, opts)
% RUN_MODELS_ALL  Run M1..M4 RJMCMC + Gibbs for all target nodes on yeast data.
% Usage:
%   results = run_models_all(yeast, true_adj, opts)
%
% See comments in original for inputs/outputs.

if nargin<3, opts = struct(); end
seed = getfield_def(opts,'seed',sum(100*clock));
rng(seed); % reproducible seed controlled by opts

%% --- Hyperparameters (as in the paper) ---
nu = 0.005;           % ασ = ν, βσ = ν  (sigma^-2 prior)
alpha_u = 2; beta_u = 0.2;
alpha_c = 3; beta_c = 3;
a_delta = 1; b_delta = 1; % for M3 p ~ Beta(a,b) integrated out

%% --- RJMCMC control (paper defaults) ---
V = getfield_def(opts,'V',100000);
burn_frac = getfield_def(opts,'burn_frac',0.5);
burn = floor(burn_frac * V);
thin = getfield_def(opts,'thin',10);
W = floor((V - burn)/thin);
F = getfield_def(opts,'F',3);        % max fan-in
p_cp = getfield_def(opts,'p_cp',0.05); % geometric param for cp prior

models = {'M1','M2','M3','M4'};

%% --- Input checks ---
[N, Tcols] = size(yeast);
if Tcols < 2, error('yeast must have at least 2 time columns'); end
if nargin < 2 || isempty(true_adj)
    true_adj = zeros(N);
end

%% --- Prepare results containers ---
results = struct();
for m = 1:numel(models)
    results.edge_scores.(models{m}) = zeros(N,N);
    results.samples.(models{m}) = cell(N,1);
    results.AUPR.(models{m}) = NaN;
end

%% --- Run models ---
for mi = 1:numel(models)
    model = models{mi};
    fprintf('\n========== Running model %s ==========\n', model);
    for target = 1:N
        fprintf(' Model %s: target %d/%d\n', model, target, N);
        [edge_probs, sample_record] = rjmcmc_target(yeast, target, model, ...
            alpha_u, beta_u, alpha_c, beta_c, nu, a_delta, b_delta, ...
            V, burn, thin, F, p_cp);
        other_idx = setdiff(1:N, target);
        results.edge_scores.(model)(target, other_idx) = edge_probs;
        results.samples.(model){target} = sample_record;
    end
    % compute AUPR (area under precision-recall)
    scores = results.edge_scores.(model);
    results.AUPR.(model) = compute_network_aupr(scores, true_adj);
    fprintf('Model %s: AUPR = %.4f\n', model, results.AUPR.(model));
end

%% --- Plot AUPR bar chart and differences ---
models_labels = models;
AUPRvals = [results.AUPR.M1, results.AUPR.M2, results.AUPR.M3, results.AUPR.M4];

figure;
bar(AUPRvals);
set(gca,'XTickLabel',models_labels);
ylabel('AUPR');
title('AUPR (area under precision-recall) per model');
saveas(gcf,'AUPR_bar.png');

% differences vs best
[bestVal, bestIdx] = max(AUPRvals);
rel_gains = bestVal - AUPRvals;
rel_gains(bestIdx) = 0;
figure;
bar(rel_gains);
set(gca,'XTickLabel',models_labels);
ylabel('AUPR gain vs best');
title(sprintf('Relative AUPR gain (best = %s)', models_labels{bestIdx}));
saveas(gcf,'AUPR_gains.png');

%% --- Trace plots for M3 (post-burn) per target ---
if isfield(results.samples,'M3')
    for target = 1:N
        samp = results.samples.M3{target}; % struct with fields: samples_graph, lambda_u_s, lambda_c_s, Hc_s ...
        if isempty(samp) || ~isfield(samp,'lambda_u_s')
            continue;
        end
        fig = figure('Visible','off','Color','w','Position',[100,100,600,360]);
        t = 1:numel(samp.lambda_u_s);
        yellow = [1 0.84 0];
        subplot(3,1,1);
        plot(t, samp.lambda_u_s, '-', 'Color', yellow, 'LineWidth', 1);
        ylabel('\lambda_u'); title(sprintf('M3 Trace target %d', target), 'FontWeight','normal');
        subplot(3,1,2);
        plot(t, samp.lambda_c_s, '-', 'Color', yellow, 'LineWidth', 1);
        ylabel('\lambda_c');
        subplot(3,1,3);
        plot(t, samp.Hc_s, '-', 'Color', yellow, 'LineWidth', 1);
        ylabel('H_c (# coupled segments)'); xlabel('Posterior sample index');
        % tighten layout a bit
        set(gca,'LooseInset',get(gca,'TightInset'));
        saveas(fig, sprintf('M3_trace_target_%d.png', target));
        close(fig);
    end
end

% Save results
save('rjmcmc_all_models_results.mat','results','-v7.3');
fprintf('Saved results -> rjmcmc_all_models_results.mat\n');

end


%%%%% ----------------- rjmcmc_target ----------------- %%%%%
function [edge_probs, samples_graph_struct] = rjmcmc_target(data, target, model, ...
    alpha_u, beta_u, alpha_c, beta_c, nu, a_delta, b_delta, V, burn, thin, F, p_cp)

[N, Tplus1] = size(data);
T = Tplus1 - 1;

[yfull, Xfull, global_idx] = build_lagged_data_and_mapping(data, target);
nvars = size(Xfull,2);

% state
pi = []; tau = [];
lambda_u = 1.0; lambda_c = 1.0; lambda_h = [];
sigma2 = var(yfull) + 1e-6;
delta_vec = [];

% storage
W = floor((V-burn)/thin);
samples_graph = false(W, nvars);
sample_idx = 0;
% diagnostics storage
lambda_u_s = nan(W,1); lambda_c_s = nan(W,1); Hc_s = nan(W,1);

% counters for debug/diagnostics
cov_prop = 0; cov_acc = 0;
cp_prop = 0; cp_acc = 0;

% For possible block-flip stats (if added later)
block_prop = 0; block_acc = 0;

for it = 1:V
    segments = get_segments_from_tau(T, tau);
    H = numel(segments);
    % ensure delta_vec for M3
    if strcmp(model,'M3')
        if H==1
            delta_vec = [];
        else
            if isempty(delta_vec)
                delta_vec = binornd(1,0.5, [1, H-1]);
            elseif numel(delta_vec) ~= (H-1)
                old = delta_vec;
                delta_vec = zeros(1, H-1);
                copyN = min(numel(old), numel(delta_vec));
                delta_vec(1:copyN) = old(1:copyN);
                if copyN < numel(delta_vec)
                    delta_vec(copyN+1:end) = binornd(1,0.5,1,numel(delta_vec)-copyN);
                end
            end
        end
    end

    % build Xh, yh
    Xh = cell(H,1); yh = cell(H,1); Th = zeros(H,1);
    for h = 1:H
        idx = segments{h};
        Th(h) = numel(idx);
        Xtmp = [ones(numel(idx),1), Xfull(idx,:)]; % intercept + covariates
        if isempty(pi)
            Xh{h} = Xtmp(:,1); % only intercept
        else
            pi_valid = pi(pi>=1 & pi <= nvars);
            Xh{h} = Xtmp(:, [1, pi_valid+1]);
        end
        yh{h} = yfull(idx);
    end

    % compute beta_tilde
    switch model
        case 'M1'
            beta_tilde = compute_beta_tilde_generic(Xh, yh, 'M1', lambda_u, lambda_c, lambda_h, delta_vec);
        case 'M2'
            beta_tilde = compute_beta_tilde_generic(Xh, yh, 'M2', lambda_u, lambda_c, lambda_h, delta_vec);
        case 'M3'
            beta_tilde = compute_beta_tilde_generic(Xh, yh, 'M3', lambda_u, lambda_c, lambda_h, delta_vec);
        case 'M4'
            if isempty(lambda_h) || numel(lambda_h)~=H
                lambda_h = ones(1,H)*lambda_c; lambda_h(1)=lambda_u;
            end
            beta_tilde = compute_beta_tilde_generic(Xh, yh, 'M4', lambda_u, lambda_c, lambda_h, delta_vec);
        otherwise
            error('Unknown model %s', model);
    end

    % Gibbs draw for Beta
    Beta = cell(H,1);
    for h=1:H
        if strcmp(model,'M1')
            mu_h = zeros(size(beta_tilde{h})); Sigmah = lambda_u*eye(numel(beta_tilde{h}));
        elseif strcmp(model,'M2')
            if h==1; mu_h=zeros(size(beta_tilde{h})); Sigmah=lambda_u*eye(numel(beta_tilde{h}));
            else mu_h=beta_tilde{h-1}; Sigmah=lambda_c*eye(numel(beta_tilde{h})); end
        elseif strcmp(model,'M3')
            if h==1; mu_h=zeros(size(beta_tilde{h})); Sigmah=lambda_u*eye(numel(beta_tilde{h}));
            else dh = delta_vec(h-1); mu_h = dh*beta_tilde{h-1}; Sigmah = (dh==1)*lambda_c*eye(numel(beta_tilde{h})) + (dh==0)*lambda_u*eye(numel(beta_tilde{h})); end
        else % M4
            if h==1; mu_h=zeros(size(beta_tilde{h})); Sigmah = lambda_h(1)*eye(numel(beta_tilde{h}));
            else mu_h=beta_tilde{h-1}; Sigmah = lambda_h(h)*eye(numel(beta_tilde{h})); end
        end
        % stable linear algebra using backslash instead of inv
        invSigma = Sigmah \ eye(size(Sigmah));
        A = invSigma + Xh{h}'*Xh{h};
        % Vbeta = sigma2 * inv(A);
        % mubeta = A \ (invSigma*mu_h + Xh{h}'*yh{h});
        rhs = invSigma*mu_h + Xh{h}'*yh{h};
        % solve
        % use chol if positive definite
        try
            R = chol(A);
            Vbeta = sigma2 * (R \ eye(size(R))') * (R \ eye(size(R)));
            mubeta = A \ rhs;
        catch
            Vbeta = sigma2 * pinv(A);
            mubeta = A \ rhs;
        end
        % sample
        try
            Beta{h} = mvnrnd(mubeta, Vbeta)'; 
        catch
            [R_chol,p_chol] = chol(Vbeta);
            if p_chol==0, z=randn(numel(mubeta),1); Beta{h}=mubeta+R_chol'*z;
            else Beta{h}=mubeta; end
        end
    end

    % Sample sigma2 collapsed (use Delta2)
    Delta2 = 0;
    for h=1:H
        % define mu_h, Sigmah again (same as above)
        if strcmp(model,'M1')
            mu_h = zeros(size(beta_tilde{h})); Sigmah = lambda_u*eye(numel(beta_tilde{h}));
        elseif strcmp(model,'M2')
            if h==1; mu_h=zeros(size(beta_tilde{h})); Sigmah=lambda_u*eye(numel(beta_tilde{h}));
            else mu_h=beta_tilde{h-1}; Sigmah=lambda_c*eye(numel(beta_tilde{h})); end
        elseif strcmp(model,'M3')
            if h==1; mu_h=zeros(size(beta_tilde{h})); Sigmah=lambda_u*eye(numel(beta_tilde{h}));
            else dh = delta_vec(h-1); mu_h = dh*beta_tilde{h-1}; Sigmah = (dh==1)*lambda_c*eye(numel(beta_tilde{h})) + (dh==0)*lambda_u*eye(numel(beta_tilde{h})); end
        else
            if h==1; mu_h=zeros(size(beta_tilde{h})); Sigmah=lambda_h(1)*eye(numel(beta_tilde{h}));
            else mu_h=beta_tilde{h-1}; Sigmah=lambda_h(h)*eye(numel(beta_tilde{h})); end
        end
        Ch = eye(numel(segments{h})) + Xh{h}*Sigmah*Xh{h}';
        % stable solve
        [R_ch,p_ch] = chol(Ch);
        if p_ch==0
            temp = Ch \ (yh{h} - Xh{h}*mu_h);
            Delta2 = Delta2 + (yh{h} - Xh{h}*mu_h)' * temp;
        else
            temp = Ch \ (yh{h} - Xh{h}*mu_h);
            Delta2 = Delta2 + (yh{h} - Xh{h}*mu_h)' * temp;
        end
    end
    shape_sigma = nu + 0.5 * T;
    rate_sigma = nu + 0.5 * Delta2;
    sigma2_inv = gamrnd(shape_sigma, 1/rate_sigma);
    sigma2 = 1/sigma2_inv;

    % Sample lambda hyperparams
    kplus1 = size(Beta{1},1);
    if strcmp(model,'M1')
        sum_bb=0; for h=1:H, sum_bb = sum_bb + Beta{h}'*Beta{h}; end
        lu_shape = alpha_u + H*(kplus1)/2;
        lu_rate = beta_u + 0.5*(1/sigma2)*sum_bb;
        lambda_u = 1 / gamrnd(lu_shape, 1/lu_rate);
    elseif strcmp(model,'M2')
        D2u = Beta{1}'*Beta{1};
        sumDc=0; for h=2:H, diff=Beta{h}-beta_tilde{h-1}; sumDc = sumDc + diff'*diff; end
        lambda_u = 1 / gamrnd(alpha_u + (kplus1)/2, 1/(beta_u + 0.5*(1/sigma2)*D2u));
        if H>1
            lambda_c = 1 / gamrnd(alpha_c + (H-1)*(kplus1)/2, 1/(beta_c + 0.5*(1/sigma2)*sumDc));
        end
    elseif strcmp(model,'M3')
        D2u_first = Beta{1}'*Beta{1};
        Hu=0; Hc=0; sum_bbu=0; sum_bbc=0;
        for h=2:H
            if delta_vec(h-1)==0
                Hu = Hu+1; sum_bbu = sum_bbu + Beta{h}'*Beta{h};
            else
                Hc = Hc+1; diff = Beta{h}-beta_tilde{h-1}; sum_bbc = sum_bbc + diff'*diff;
            end
        end
        lambda_u = 1 / gamrnd(alpha_u + (1+Hu)*(kplus1)/2, 1/(beta_u + 0.5*(1/sigma2)*(D2u_first + sum_bbu)));
        if Hc>0
            lambda_c = 1 / gamrnd(alpha_c + Hc*(kplus1)/2, 1/(beta_c + 0.5*(1/sigma2)*sum_bbc));
        end
    else % M4
        D2u = Beta{1}'*Beta{1};
        lambda_h(1) = 1 / gamrnd(alpha_u + (kplus1)/2, 1/(beta_u + 0.5*(1/sigma2)*D2u));
        for h=2:H
            diff = Beta{h} - beta_tilde{h-1}; D2k = diff'*diff;
            lambda_h(h) = 1 / gamrnd(alpha_c + (kplus1)/2, 1/(beta_c + 0.5*(1/sigma2)*D2k));
        end
    end

    % For M3: sample delta indicators collapsed (single-site Gibbs)
    if strcmp(model,'M3') && H>1
        for k = 2:H
            delta_curr = delta_vec;
            delta_try = delta_curr; delta_try(k-1)=1;
            loglik1 = marginal_loglik_given_theta(Xh, yh, delta_try, lambda_u, lambda_c, lambda_h, model, nu);
            logprior1 = log_prior_delta(delta_try, a_delta, b_delta);
            delta_try0 = delta_curr; delta_try0(k-1)=0;
            loglik0 = marginal_loglik_given_theta(Xh, yh, delta_try0, lambda_u, lambda_c, lambda_h, model, nu);
            logprior0 = log_prior_delta(delta_try0, a_delta, b_delta);
            maxlog = max([loglik1+logprior1, loglik0+logprior0]);
            p1 = exp((loglik1+logprior1)-maxlog);
            p0 = exp((loglik0+logprior0)-maxlog);
            prob1 = p1/(p1+p0+eps);
            delta_vec(k-1) = rand < prob1;
        end
    end

    % RJ moves: covariate and changepoint
    [pi, accepted_cov] = covariate_move(pi, nvars, F, Xfull, yfull, tau, model, lambda_u, lambda_c, lambda_h, delta_vec, nu, a_delta, b_delta, alpha_u, beta_u, alpha_c, beta_c);
    cov_prop = cov_prop + 1; if accepted_cov, cov_acc = cov_acc + 1; end

    [tau, delta_vec, lambda_h] = changepoint_move(pi, tau, T, p_cp, Xfull, yfull, model, lambda_u, lambda_c, lambda_h, delta_vec, nu, a_delta, b_delta, alpha_c, beta_c);
    cp_prop = cp_prop + 1; if cp_accepted, cp_acc = cp_acc + 1; end

    % store if past burn & according to thin
    if it > burn && mod(it-burn, thin) == 0
        sample_idx = sample_idx + 1;
        samples_graph(sample_idx, :) = false;
        if ~isempty(pi), samples_graph(sample_idx, pi) = true; end
        % diagnostics for M3
        if strcmp(model,'M3')
            lambda_u_s(sample_idx) = lambda_u;
            lambda_c_s(sample_idx) = lambda_c;
            Hc_s(sample_idx) = sum(delta_vec);
        end
        if sample_idx >= W, break; end
    end
end

edge_probs = mean(samples_graph,1);

% return sample diagnostics struct
samples_graph_struct = struct();
samples_graph_struct.samples_graph = samples_graph;
samples_graph_struct.lambda_u_s = lambda_u_s;
samples_graph_struct.lambda_c_s = lambda_c_s;
samples_graph_struct.Hc_s = Hc_s;
samples_graph_struct.global_idx = global_idx;
% diagnostics counters
samples_graph_struct.cov_prop = cov_prop;
samples_graph_struct.cov_acc = cov_acc;
samples_graph_struct.cp_prop = cp_prop;
samples_graph_struct.cp_acc = cp_acc;
samples_graph_struct.block_prop = block_prop;
samples_graph_struct.block_acc = block_acc;

end


%%%%% ----------------- Helper functions ----------------- %%%%%

function [yfull, Xfull, global_idx] = build_lagged_data_and_mapping(data, target)
[N, Tplus1] = size(data);
T = Tplus1 - 1;
yfull = zeros(T,1); Xfull = zeros(T, N-1);
for t = 1:T
    yfull(t) = data(target, t+1);
    row = data(:, t);
    row(target) = [];
    Xfull(t, :) = row';
end
global_idx = setdiff(1:N, target);
end


function beta_tilde = compute_beta_tilde_generic(Xh, yh, model, lambda_u, lambda_c, lambda_h, delta_vec)
H = numel(Xh);
beta_tilde = cell(H,1);
for h=1:H
    Xh_cur = Xh{h};
    if isempty(Xh_cur) || isempty(yh) || isempty(yh{h})
        if ~isempty(Xh_cur)
            beta_tilde{h} = zeros(size(Xh_cur,2),1);
        else
            beta_tilde{h} = zeros(0,1);
        end
        continue;
    end
    if h==1
        if strcmp(model,'M4')
            Sigma_prior = lambda_h(1) * eye(size(Xh_cur,2));
        else
            Sigma_prior = lambda_u * eye(size(Xh_cur,2));
        end
        invSigma = Sigma_prior \ eye(size(Sigma_prior));
        A = invSigma + Xh_cur' * Xh_cur;
        beta_tilde{1} = A \ (Xh_cur' * yh{1});
    else
        if strcmp(model,'M1')
            mu_prior = zeros(size(beta_tilde{h-1}));
            Sigma_prior = lambda_u * eye(size(Xh_cur,2));
        elseif strcmp(model,'M2')
            mu_prior = beta_tilde{h-1};
            Sigma_prior = lambda_c * eye(size(Xh_cur,2));
        elseif strcmp(model,'M3')
            dh = 0; if ~isempty(delta_vec) && numel(delta_vec) >= (h-1), dh = delta_vec(h-1); end
            mu_prior = dh * beta_tilde{h-1};
            if dh==1, Sigma_prior = lambda_c * eye(size(Xh_cur,2)); else Sigma_prior = lambda_u * eye(size(Xh_cur,2)); end
        else % M4
            mu_prior = beta_tilde{h-1};
            Sigma_prior = lambda_h(h) * eye(size(Xh_cur,2));
        end
        invSigma = Sigma_prior \ eye(size(Sigma_prior));
        A = invSigma + Xh_cur' * Xh_cur;
        beta_tilde{h} = A \ (invSigma * mu_prior + Xh_cur' * yh{h});
    end
end
end


function segments = get_segments_from_tau(T, tau)
if isempty(tau), segments={1:T}; return; end
tau_sorted = sort(tau);
boundaries = [0, tau_sorted, T];
H = numel(boundaries)-1;
segments = cell(H,1);
for h=1:H
    segments{h} = (boundaries(h)+1):boundaries(h+1);
end
end


function logp = marginal_loglik_given_theta(Xh, yh, delta_vec, lambda_u, lambda_c, lambda_h, model, nu)
H = numel(Xh);
T_total = 0; sum_logdet = 0; Delta2 = 0;
beta_tilde = compute_beta_tilde_generic(Xh, yh, model, lambda_u, lambda_c, lambda_h, delta_vec);

for h=1:H
    Xh_h = Xh{h}; yh_h = []; if numel(yh) >= h, yh_h = yh{h}; end
    if ~isempty(yh_h) && size(yh_h,2)>1, yh_h = yh_h(:); end
    Th = size(Xh_h,1); kplus1 = size(Xh_h,2);
    if isempty(yh_h), yh_h = zeros(Th,1);
    elseif numel(yh_h) ~= Th
        minlen = min(numel(yh_h), Th);
        if minlen == 0, yh_h = zeros(Th,1);
        else yh_h = yh_h(1:minlen); if minlen < Th, yh_h = [yh_h; zeros(Th-minlen,1)]; end; Xh_h = Xh_h(1:minlen,:); Th=minlen;
        end
    end
    if strcmp(model,'M1')
        mu_h = zeros(kplus1,1); Sigmah = lambda_u * eye(kplus1);
    elseif strcmp(model,'M2')
        if h==1, mu_h=zeros(kplus1,1); Sigmah=lambda_u*eye(kplus1); else prev=beta_tilde{h-1}; mu_h=zeros(kplus1,1); if ~isempty(prev), copyN=min(numel(prev),kplus1); mu_h(1:copyN)=prev(1:copyN); end; Sigmah=lambda_c*eye(kplus1); end
    elseif strcmp(model,'M3')
        if h==1, mu_h=zeros(kplus1,1); Sigmah=lambda_u*eye(kplus1);
        else dh=0; if ~isempty(delta_vec) && numel(delta_vec)>=(h-1), dh=delta_vec(h-1); end; prev=beta_tilde{h-1}; mu_h=zeros(kplus1,1); if ~isempty(prev), copyN=min(numel(prev),kplus1); mu_h(1:copyN)=prev(1:copyN); end; mu_h = dh*mu_h; Sigmah = (dh==1)*lambda_c*eye(kplus1) + (dh==0)*lambda_u*eye(kplus1);
        end
    else % M4
        if h==1, mu_h=zeros(kplus1,1); Sigmah = lambda_h(1)*eye(kplus1);
        else prev=beta_tilde{h-1}; mu_h=zeros(kplus1,1); if ~isempty(prev), copyN=min(numel(prev),kplus1); mu_h(1:copyN)=prev(1:copyN); end; if numel(lambda_h)>=h, Sigmah=lambda_h(h)*eye(kplus1); else Sigmah=lambda_c*eye(kplus1); end
        end
    end

    if size(Xh_h,2) ~= numel(mu_h)
        new_mu = zeros(size(Xh_h,2),1); copyN=min(numel(mu_h),size(Xh_h,2)); new_mu(1:copyN)=mu_h(1:copyN); mu_h=new_mu; Sigmah=eye(size(Xh_h,2))*(trace(Sigmah)/max(1,numel(mu_h)));
    end

    Ch = eye(Th) + Xh_h * Sigmah * Xh_h';
    [R,p] = chol(Ch);
    if p==0
        sum_logdet = sum_logdet + 2*sum(log(diag(R)));
        rhs = yh_h - Xh_h*mu_h;
        if numel(rhs) ~= Th
            rhs = rhs(1:min(numel(rhs),Th));
            if numel(rhs) < Th, rhs = [rhs; zeros(Th-numel(rhs),1)]; end
        end
        temp = Ch \ rhs;
        Delta2 = Delta2 + (rhs' * temp);
    else
        sum_logdet = sum_logdet + log(abs(det(Ch))+1e-12);
        rhs = yh_h - Xh_h*mu_h; rhs = rhs(:);
        if numel(rhs) ~= Th, rhs = rhs(1:min(numel(rhs),Th)); if numel(rhs) < Th, rhs = [rhs; zeros(Th-numel(rhs),1)]; end; end
        temp = Ch \ rhs;
        Delta2 = Delta2 + (rhs' * temp);
    end
    T_total = T_total + Th;
end

a_sigma = nu; b_sigma = nu;
logp = gammaln(T_total/2 + a_sigma) - gammaln(a_sigma) - (T_total/2)*log(pi) + a_sigma*log(2*b_sigma) - 0.5*sum_logdet ...
    - (T_total/2 + a_sigma) * log(2*b_sigma + Delta2 + eps);
end


function lp = log_prior_delta(delta_vec, a, b)
Hminus1 = numel(delta_vec);
s = sum(delta_vec);
lp = gammaln(a+b) - (gammaln(a) + gammaln(b)) + gammaln(a + s) + gammaln(b + (Hminus1 - s)) - gammaln(a + b + Hminus1);
end


function [pi_new, accepted] = covariate_move(pi, nvars, F, Xfull, yfull, tau, model, lambda_u, lambda_c, lambda_h, delta_vec, nu, a_delta, b_delta, alpha_u, beta_u, alpha_c, beta_c)
% Propose add/remove/exchange and accept/reject with correct Hastings ratio (log-scale)
accepted = false;
pi_new = pi;
moves = {};
if numel(pi) < F, moves{end+1} = 'add'; end
if numel(pi) > 0, moves{end+1} = 'remove'; end
if numel(pi) > 0 && numel(pi) < nvars, moves{end+1} = 'exchange'; end
if isempty(moves), return; end
move = moves{randi(numel(moves))};

switch move
    case 'add'
        candidates = setdiff(1:nvars, pi);
        if isempty(candidates), return; end
        j = candidates(randi(numel(candidates)));
        pi_cand = sort([pi, j]);
        % Hastings ratio HR = (n - |pi|) / |pi_cand|
        HR = (nvars - numel(pi)) / max(1,numel(pi_cand));
    case 'remove'
        j = pi(randi(numel(pi)));
        pi_cand = setdiff(pi, j);
        % HR = |pi| / (n - |pi_cand|)
        HR = max(1,numel(pi)) / max(1,(nvars - numel(pi_cand)));
    case 'exchange'
        out = pi(randi(numel(pi)));
        ins = setdiff(1:nvars, pi);
        in = ins(randi(numel(ins)));
        pi_cand = sort([setdiff(pi, out), in]);
        HR = 1;
    otherwise
        return;
end

Xh_curr = build_Xh_for_pi(Xfull, yfull, pi, tau);
Xh_prop = build_Xh_for_pi(Xfull, yfull, pi_cand, tau);

logp_curr = marginal_loglik_given_theta(Xh_curr.Xh, Xh_curr.yh, delta_vec, lambda_u, lambda_c, lambda_h, model, nu);
logp_prop = marginal_loglik_given_theta(Xh_prop.Xh, Xh_prop.yh, delta_vec, lambda_u, lambda_c, lambda_h, model, nu);

% log-scale acceptance including HR (and prior ratio if needed)
logr = (logp_prop - logp_curr) + log(HR + eps);
if log(rand) < min(0, logr)
    pi_new = pi_cand; accepted = true;
end
end


function out = build_Xh_for_pi(Xfull, yfull, pi, tau)
segments = get_segments_from_tau(size(Xfull,1), tau);
H = numel(segments);
Xh = cell(H,1); yh = cell(H,1);
for h=1:H
    idx = segments{h};
    pi_valid = pi(pi>=1 & pi<=size(Xfull,2));
    if isempty(pi_valid)
        Xtmp = ones(numel(idx),1);
    else
        Xtmp = [ones(numel(idx),1), Xfull(idx, pi_valid)];
    end
    Xh{h} = Xtmp;
    if ~isempty(yfull)
        y_seg = yfull(idx);
        if size(y_seg,1) ~= size(Xtmp,1)
            minlen = min(size(y_seg,1), size(Xtmp,1));
            y_seg = y_seg(1:minlen,:);
            Xtmp = Xtmp(1:minlen,:);
            Xh{h} = Xtmp;
        end
        yh{h} = y_seg;
    else
        yh{h} = zeros(size(Xtmp,1),1);
    end
end
out.Xh = Xh; out.yh = yh;
end


function [tau_new, delta_vec_new, lambda_h_new] = changepoint_move(pi, tau, T, p_cp, Xfull, yfull, model, lambda_u, lambda_c, lambda_h, delta_vec, nu, a_delta, b_delta, alpha_c, beta_c)
% Propose birth/death/realloc on changepoints. Returns accepted flag for diagnostics.
tau_new = tau; delta_vec_new = delta_vec; lambda_h_new = lambda_h;
accepted = false;
m = numel(tau);
if m==0, move='birth'; elseif m >= (T-1), move='death'; else
    moves = {'birth','death','realloc'}; move = moves{randi(3)};
end

switch move
    case 'birth'
        available = setdiff(1:(T-1), tau); if isempty(available), return; end
        newcp = available(randi(numel(available))); tau_prop = sort([tau, newcp]);
        if strcmp(model,'M3')
            H_new = numel(get_segments_from_tau(T, tau_prop));
            delta_prop = binornd(1,0.5, [1, H_new-1]); % sample new deltas for new segmentation
        else delta_prop = delta_vec; end
        if strcmp(model,'M4')
            H_new = numel(get_segments_from_tau(T, tau_prop));
            % sample new lambda_h from prior for the new segments (better mixing)
            lambda_prop = ones(1,H_new);
            lambda_prop(1) = lambda_u;
            for hh=2:H_new
                lambda_prop(hh) = 1 / gamrnd(alpha_c, 1/beta_c);
            end
        else lambda_prop = lambda_h; end
        Xh_old = build_Xh_full(Xfull, tau); Xh_new = build_Xh_full(Xfull, tau_prop);
        loglik_old = marginal_loglik_given_theta(Xh_old.Xh, Xh_old.yh, delta_vec, lambda_u, lambda_c, lambda_h, model, nu);
        loglik_new = marginal_loglik_given_theta(Xh_new.Xh, Xh_new.yh, delta_prop, lambda_u, lambda_c, lambda_prop, model, nu);
        logprior_tau_old = log_prior_tau(tau, T, p_cp); logprior_tau_new = log_prior_tau(tau_prop, T, p_cp);
        if strcmp(model,'M3'), logprior_delta_old = log_prior_delta(delta_vec, a_delta, b_delta); logprior_delta_new = log_prior_delta(delta_prop, a_delta, b_delta);
        else logprior_delta_old=0; logprior_delta_new=0; end
        % Hastings ratio for birth/death (asymmetric proposals)
        HR = ((T-1 - m)>0) * ((T-1 - m) / (m+1));
        % c_tau factor for M3
        c_tau = 1;
        if strcmp(model,'M3')
            c_tau = 1/2; % c_{tau,B} = 1/2
        end
        logA = (loglik_new + logprior_tau_new + logprior_delta_new) - (loglik_old + logprior_tau_old + logprior_delta_old) + log(HR+eps) + log(c_tau+eps);
        if log(rand) < min(0, logA)
            tau_new=tau_prop; delta_vec_new=delta_prop; if strcmp(model,'M4'), lambda_h_new=lambda_prop; end;
            accepted = true;
        end

    case 'death'
        if isempty(tau), return; end
        idx_rm = randi(numel(tau)); tau_prop = tau; tau_prop(idx_rm)=[]; 
        if strcmp(model,'M3')
            H_new = numel(get_segments_from_tau(T, tau_prop));
            if H_new==1, delta_prop = []; else delta_prop = delta_vec; if numel(delta_prop)>0
                    if idx_rm <= numel(delta_prop), delta_prop(idx_rm)=[]; else delta_prop(end)=[]; end
                end
            end
        else delta_prop = delta_vec; end
        lambda_prop = lambda_h;
        Xh_old = build_Xh_full(Xfull, tau); Xh_new = build_Xh_full(Xfull, tau_prop);
        loglik_old = marginal_loglik_given_theta(Xh_old.Xh, Xh_old.yh, delta_vec, lambda_u, lambda_c, lambda_h, model, nu);
        loglik_new = marginal_loglik_given_theta(Xh_new.Xh, Xh_new.yh, delta_prop, lambda_u, lambda_c, lambda_prop, model, nu);
        logprior_tau_old = log_prior_tau(tau, T, p_cp); logprior_tau_new = log_prior_tau(tau_prop, T, p_cp);
        if strcmp(model,'M3'), logprior_delta_old = log_prior_delta(delta_vec, a_delta, b_delta); logprior_delta_new = log_prior_delta(delta_prop, a_delta, b_delta); else logprior_delta_old=0; logprior_delta_new=0; end
        HR = (m>0) * (m / (T - m));
        % c_tau factor for death in M3
        c_tau = 1;
        if strcmp(model,'M3')
            c_tau = 2; % c_{tau,D} = 2
        end
        logA = (loglik_new + logprior_tau_new + logprior_delta_new) - (loglik_old + logprior_tau_old + logprior_delta_old) + log(HR+eps) + log(c_tau+eps);
        if log(rand) < min(0, logA)
            tau_new=tau_prop; delta_vec_new=delta_prop; if strcmp(model,'M4'), lambda_h_new=lambda_prop; end;
            accepted = true;
        end

    case 'realloc'
        if isempty(tau), return; end
        idx_rm = randi(numel(tau)); available = setdiff(1:(T-1), tau); if isempty(available), return; end
        newcp = available(randi(numel(available))); tau_prop = tau; tau_prop(idx_rm)=newcp; tau_prop=sort(tau_prop);
        delta_prop = delta_vec; lambda_prop = lambda_h;
        Xh_old = build_Xh_full(Xfull, tau); Xh_new = build_Xh_full(Xfull, tau_prop);
        loglik_old = marginal_loglik_given_theta(Xh_old.Xh, Xh_old.yh, delta_vec, lambda_u, lambda_c, lambda_h, model, nu);
        loglik_new = marginal_loglik_given_theta(Xh_new.Xh, Xh_new.yh, delta_prop, lambda_u, lambda_c, lambda_prop, model, nu);
        logprior_tau_old = log_prior_tau(tau, T, p_cp); logprior_tau_new = log_prior_tau(tau_prop, T, p_cp);
        % c_tau for realloc = 1
        logA = (loglik_new + logprior_tau_new) - (loglik_old + logprior_tau_old);
        if log(rand) < min(0, logA)
            tau_new=tau_prop; delta_vec_new=delta_prop; lambda_h_new=lambda_prop;
            accepted = true;
        end
end
end


function out = build_Xh_full(Xfull, tau)
segments = get_segments_from_tau(size(Xfull,1), tau);
H = numel(segments);
Xh = cell(H,1); yh = cell(H,1);
for h=1:H
    idx = segments{h};
    Xh{h} = [ones(numel(idx),1), Xfull(idx,:)];
    yh{h} = []; 
end
out.Xh = Xh; out.yh = yh;
end


function lp = log_prior_tau(tau, T, p)
H = numel(tau) + 1;
lp = (T-1 - (H-1))*log(1-p) + (H-1)*log(p);
end


function AUPR = compute_network_aupr(scores, true_adj)
N = size(scores,1);
pred_scores = []; labels = [];
for i=1:N
    for j=1:N
        if i==j, continue; end
        pred_scores(end+1) = scores(i,j); %#ok<AGROW>
        labels(end+1) = (true_adj(i,j) ~= 0);
    end
end
[sc_sorted, idx] = sort(pred_scores, 'descend');
labels_sorted = labels(idx);
P = cumsum(labels_sorted) ./ (1:length(labels_sorted));
R = cumsum(labels_sorted) / (sum(labels_sorted)+eps);
R_prev = 0; AP = 0;
for k=1:length(R)
    AP = AP + (R(k) - R_prev) * P(k);
    R_prev = R(k);
end
AUPR = AP;
end


function val = getfield_def(s, name, def)
if isfield(s, name), val = s.(name); else val = def; end
end
