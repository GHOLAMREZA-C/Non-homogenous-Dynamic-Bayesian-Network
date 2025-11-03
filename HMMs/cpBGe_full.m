function Results = cpBGe_full(data_on, data_off, steps, step_iterations, lambda_snr, nue_var, K_VEC)
    % Wrapper: اجرای مدل روی داده‌ی on/off
    Results = PROC_cpBGe_2(data_on, data_off, steps, step_iterations, lambda_snr, nue_var, K_VEC);
end

function demo_cpBGe_full()
% ===================== DEMO (نمونهٔ اجرا) =====================
% مثالِ استفاده برای داده‌های مخمر:
% data_on_original  : [5 x T_on]  (ستون 1 دورهٔ شستشو → حذف می‌شود)
% data_off_original : [5 x T_off] (ستون 1 دورهٔ شستشو → حذف می‌شود)
% ----------------------------------------------------------------

% ---- 1) آماده‌سازی داده‌ها مطابق پیشنهاد شما
% load your data here (replace these lines with your I/O)
% data_on_original  = ... ;   % 5 x T_on
% data_off_original = ... ;   % 5 x T_off
% [data_on, data_off] = PREPARE_THE_YEAST_DATA(data_on_original, data_off_original);

% برای نمونه: اگر فقط یک شرایط داری، همین data_on کافیست.
% اگر هر دو را داری، بهتره از مسیر دوشرایطه استفاده کنی:

% ---- 2) هایپرپارامترها و اجرا (دو شرایط):
% تنظیمات پیشنهادی (می‌تونی تغییر بدی)
steps            = 2000;     % کل گام‌ها
step_iterations  = 1;        % تعداد حرکت‌های MCMC در هر استپ بیرونی
lambda_snr       = 1;        % میانگین اولیهٔ نسبت سیگنال به نویز
nue_var          = 10;       % درجه آزادی (Inverse-Gamma)
K_VEC            = 2*ones(5,1);  % تعداد مؤلفه‌های اولیه برای هر گره (می‌تونه 1 شروع بشه)

% وقتی هر دو شرایط رو داری:
% data_1 = data_on;  data_2 = data_off;
% Run = PROC_cpBGe_2(data_1, data_2, steps, step_iterations, lambda_snr, nue_var, K_VEC);

% اگر فقط یک شرایط داری:
% data_single = data_on;   % یا data_off
% MATRIX = ones(size(data_single,1), size(data_single,2)-1); % تخصیص اولیه
% Run = PROC_cpBGe(data_single, steps, step_iterations, lambda_snr, nue_var, MATRIX, K_VEC);

% disp(Run.Log_Scores(end))
end

% =================================================================
% =================== آماده‌سازی دادهٔ مخمر =======================
% =================================================================
function [data_on,data_off] = PREPARE_THE_YEAST_DATA(data_on_original,data_off_original)
% remove washing periods
data_on  = data_on_original(:,2:end);
data_off = data_off_original(:,2:end);

[n, m_1] = size(data_on);
[~, m_2] = size(data_off);

% Merge
data = [data_on, data_off];

% Combine all 5 genes in one vector
VEC = [];
for i=1:5
    VEC = [VEC, data(i,:)];
end

% Global z-score
mu = mean(VEC);
sd = std(VEC);
if sd == 0, sd = 1; end
data = (data - mu)/sd;

% Split back
data_on  = data(:,1:m_1);
data_off = data(:,m_1+1:m_1+m_2);
end

% =================================================================
% ====================== هستهٔ cpBGe ==============================
% =================================================================
function [Run] = PROC_cpBGe(data, steps, step_iterations, lambda_snr, nue_var, MATRIX, K_VEC)
global DATA_ALL Prior lookup_table alpha_snr beta_snr

[DATA_ALL] = SHIFT_DATA(data);

[n_nodes, n_obs] = size(DATA_ALL{1});
n_nodes = n_nodes - 1;

% Prior over fan-in (lookup via p0)
Prior = zeros(n_nodes+1,1);

% Beta prior پارامتر p_0 برای حرکات AE
% AE lookup
p_0 = 0.2;
lookup_table = zeros(1,n_obs);
for n = 1:n_obs
    try
        % حل فقط روی بازه‌ی مثبت
        f = @(para) exp(gammaln(2*para) - gammaln(para) + ...
                        gammaln(para+n) - gammaln((2*para)+n)) - p_0/2;
        z = fzero(f,[0.1,50]);   % بازه محدود → همیشه مثبت
        lookup_table(n) = max(z,2);
    catch
        % اگر fzero شکست خورد → مقدار پیش‌فرض 2
        lookup_table(n) = 2;
    end
end



% گاما-پریور برای lambda_snr
alpha_snr = 2;  beta_snr = 2;

kmax = 10;
DAG = zeros(n_nodes,n_nodes);
n_plus = n_nodes+1;

mue_0   = zeros(n_plus,1);
Cov_mat = eye(n_plus);

lambda_snr_vec  = lambda_snr * ones(n_nodes,1);

[Run] = INITIALISE_cpBGe(DATA_ALL, DAG, steps, mue_0, Cov_mat, nue_var, lambda_snr_vec, MATRIX, K_VEC);
[Run] = START_cpBGe(DATA_ALL, steps, step_iterations, mue_0, Cov_mat, Run, nue_var, kmax);
end

function [Run] = PROC_cpBGe_2(data_1, data_2, steps, step_iterations, lambda_snr, nue_var, K_VEC)
global DATA_ALL Prior lookup_table alpha_snr beta_snr

[n_nodes, m1] = size(data_1);
[~,        m2] = size(data_2);

[DATA_1] = SHIFT_DATA(data_1);
[DATA_2] = SHIFT_DATA(data_2);

for node=1:n_nodes
    DATA_ALL{node} = [DATA_1{node}, DATA_2{node}];
end

MATRIX = ones(n_nodes, m1+m2-2);

[n_nodes, n_obs] = size(DATA_ALL{1});
n_nodes = n_nodes - 1;

% Prior over fan-in
Prior = zeros(n_nodes+1,1);

% AE lookup
p_0 = 0.2;
lookup_table = zeros(1,n_obs);
for n = 1:n_obs
    try
        % حل فقط روی بازه‌ی مثبت
        f = @(para) exp(gammaln(2*para) - gammaln(para) + ...
                        gammaln(para+n) - gammaln((2*para)+n)) - p_0/2;
        z = fzero(f,[0.1,50]);   % بازه محدود → همیشه مثبت
        lookup_table(n) = max(z,2);
    catch
        % اگر fzero شکست خورد → مقدار پیش‌فرض 2
        lookup_table(n) = 2;
    end
end


% Gamma prior for lambda_snr
alpha_snr = 2; beta_snr = 2;

kmax = 10;
DAG = zeros(n_nodes,n_nodes);
n_plus = n_nodes+1;

mue_0   = zeros(n_plus,1);
Cov_mat = eye(n_plus);

lambda_snr_vec  = lambda_snr  * ones(n_nodes,1);

[Run] = INITIALISE_cpBGe(DATA_ALL, DAG, steps, mue_0, Cov_mat, nue_var, lambda_snr_vec, MATRIX, K_VEC);
[Run] = START_cpBGe(DATA_ALL, steps, step_iterations, mue_0, Cov_mat, Run, nue_var, kmax);
end

function [DATA_SHIFTED] = SHIFT_DATA(data)
[n, t] = size(data);
n_plus = n+1; % Cov matrices are (n+1)x(n+1)

for node_i=1:n
    obs                  = 1:(t-1);
    data_new             = zeros(n_plus,t-1);
    data_new(1:n,obs)    = data(1:n,1:(t-1));
    data_new(n+1,obs)    = data(node_i,2:t);
    DATA_SHIFTED{node_i} = data_new;
end
end

% ===================== INITIALISE / START =======================
function [Run] = INITIALISE_cpBGe(DATA_ALL, DAG, steps, mue_0, Cov_mat, nue_var, lambda_snr_vec, MATRIX, K_VEC)
n_nodes = length(DATA_ALL);
for node_i=1:n_nodes
    data = DATA_ALL{node_i};
    for component=1:max(MATRIX(node_i,:))
        DATA{node_i}{component} = data(:,MATRIX(node_i,:)==component);
    end
end

log_score = COMPUTE_LOG_SCORE(DATA, DAG, MATRIX, K_VEC, mue_0, Cov_mat, nue_var, lambda_snr_vec);

for i=1:ceil(steps/2)
    Run.dag{i}             = 0;
    Run.matrix{i}          = 0;
    Run.Log_Scores(i)      = 0;
    Run.lambda_snr_vec{i}  = 0;
    Run.K_VEC{i}           = 0;
end

Run.dag{1}            = DAG;
Run.matrix{1}         = MATRIX;
Run.Log_Scores(1)     = log_score;
Run.steps(1)          = 1;
Run.lambda_snr_vec{1} = lambda_snr_vec;
Run.K_VEC{1}          = K_VEC;
end

function [Run] = START_cpBGe(DATA_ALL, steps, step_iterations, mue_0, Cov_mat, Run, nue_var, kmax)
fan_in = 3;

last            = Run.steps(1);
DAG             = Run.dag{last};
MATRIX          = Run.matrix{last};
K_VEC           = Run.K_VEC{last};
log_score       = Run.Log_Scores(last);
lambda_snr_vec  = Run.lambda_snr_vec{last};

fprintf('\n###########################################################\n')
fprintf('Mixture DBN MCMC started\n')
fprintf('###########################################################\n')
fprintf('Initial log-score: %1.5f \n',log_score)
fprintf('###########################################################\n\n')

Counter = 1;
for i = last:steps
    [DAG, log_score, MATRIX, K_VEC, lambda_snr_vec, nue_var] = ...
        MCMC_INNER(step_iterations, DAG, fan_in, log_score, MATRIX, K_VEC, DATA_ALL, mue_0, Cov_mat, nue_var, lambda_snr_vec, kmax);
    Trace.log_score(i) = log_score;
    Trace.edge_count(i) = sum(DAG(:));

    if (i>=floor(steps/2))
        Run.dag{Counter}              = DAG;
        Run.matrix{Counter}           = MATRIX;
        Run.K_VEC{Counter}            = K_VEC;
        Run.Log_Scores(Counter)       = log_score;
        Run.steps(1)                  = i+1;
        Run.lambda_snr_vec{Counter}   = lambda_snr_vec;
        Run.Trace = Trace;
        Counter = Counter+1;
    end
    try
        S = numel(Run.dag);
        if S > 0
            n_nodes = size(Run.dag{1},1);
            edge_post = zeros(n_nodes,n_nodes);
            for s = 1:S
                edge_post = edge_post + Run.dag{s};
            end
            Run.edge_post = edge_post / S;
        else
            Run.edge_post = [];
        end
    catch
        Run.edge_post = [];
    end
end
end

% ======================= MCMC INNER LOOP ========================
function [DAG, log_score, MATRIX, K_VEC, lambda_snr_vec, nue_var] = ...
    MCMC_INNER(step_iterations, DAG, fan_in, log_score, MATRIX, K_VEC, DATA_ALL, mue_0, Cov_mat, nue_var, lambda_snr_vec, kmax)

[n_parents, n_nodes] = size(DAG);

for t=1:step_iterations
for i_node=1:n_nodes
    DATA     = [];
    DATA_NEW = [];

    x = rand(1);
    if (x<0.5)
        % ----- Add/Delete or Exchange parent -----
        y = rand(1);
        if (y<0.5)
            % Addition/Deletion
            child_node = i_node;
            old_parents = DAG(:,child_node);
            new_parents = old_parents;

            parents_card_old = sum(old_parents);
            parents_indicis_old = find(old_parents);

            if (parents_card_old<fan_in)
                neighbours_old = n_parents-1;
                indicis = randperm(n_parents);
                xidx = indicis(1);
                if (xidx==child_node), xidx = indicis(2); end
                parent_index = xidx;
                new_parents(parent_index,1) = 1 - new_parents(parent_index,1);
            else
                xidx = randperm(fan_in); xidx = xidx(1);
                parent_index = parents_indicis_old(xidx);
                new_parents(parent_index,1) = 0;
                neighbours_old = parents_card_old;
            end

            parents_card_new = sum(new_parents);
            if (parents_card_new<fan_in), neighbours_new = n_parents-1; else, neighbours_new = parents_card_new; end

            DAG_NEW = DAG;
            DAG_NEW(:,child_node) = new_parents;

            data = DATA_ALL{child_node};
            k_i = max(MATRIX(child_node,:));
            for component=1:k_i
                DATA{child_node}{component} = data(:,MATRIX(child_node,:)==component);
            end

            local_score_new = COMPUTE_LOCAL_LOG_SCORE(DATA, DAG_NEW, MATRIX, child_node, mue_0, Cov_mat, nue_var, lambda_snr_vec);
            local_score_old = COMPUTE_LOCAL_LOG_SCORE(DATA, DAG,     MATRIX, child_node, mue_0, Cov_mat, nue_var, lambda_snr_vec);

            A = exp(local_score_new - local_score_old + log(neighbours_old) - log(neighbours_new));
            if (rand(1) < A)
                DAG = DAG_NEW;
                log_score = log_score + local_score_new - local_score_old;
            end
        else
            % Exchange
            child_node = i_node;
            old_parents = find(DAG(:,child_node));
            parents_card_old = length(old_parents);

            if (parents_card_old>0)
                DAG_NEW = DAG;
                indicis = randperm(parents_card_old); idx = indicis(1);
                parent_old_index = old_parents(idx);

                candidate_parents = find(DAG(:,child_node)==0);
                candidates_card = length(candidate_parents);
                indicis = randperm(candidates_card); idx = indicis(1);
                parent_new_index = candidate_parents(idx);
                if(parent_new_index==child_node)
                    idx = indicis(2);
                    parent_new_index = candidate_parents(idx);
                end

                DAG_NEW(parent_old_index,child_node) = 0;
                DAG_NEW(parent_new_index,child_node) = 1;

                data = DATA_ALL{child_node};
                k_i = max(MATRIX(child_node,:));
                for component=1:k_i
                    DATA{child_node}{component} = data(:,MATRIX(child_node,:)==component);
                end

                local_score_new = COMPUTE_LOCAL_LOG_SCORE(DATA, DAG_NEW, MATRIX, child_node, mue_0, Cov_mat, nue_var, lambda_snr_vec);
                local_score_old = COMPUTE_LOCAL_LOG_SCORE(DATA, DAG,     MATRIX, child_node, mue_0, Cov_mat, nue_var, lambda_snr_vec);

                A = exp(local_score_new - local_score_old);
                if (rand(1) < A)
                    DAG = DAG_NEW;
                    log_score = log_score + local_score_new - local_score_old;
                end
            end
        end

    elseif(x<0.7)
        % ----- AE move (change k) -----
        k      = K_VEC(i_node);
        vector = MATRIX(i_node,:);

        if(k==1)
            EJECTION = 1; EA_ratio = 1/2;
        elseif(k==kmax)
            EJECTION = 0; EA_ratio = 2;
        else
            EJECTION = rand(1)>0.5; EA_ratio = 1;
        end
        if(EJECTION==0 && k==2), EA_ratio = 1/2; end
        if(EJECTION==1 && k==kmax-1), EA_ratio = 2; end

        if (EJECTION==1)
            indicis = randperm(k); j1 = indicis(1); j2 = k+1;
            obs_in_j1 = find(vector==j1); n_j1 = length(obs_in_j1);
            global lookup_table
            para = lookup_table(max([1,n_j1]));
            pE = betarnd(para,para);

            u = rand(1,n_j1);
            indicis_out  = find(u<=pE);
            indicis_rest = find(u> pE);

            obs_in_j2_tilde = obs_in_j1(indicis_out);
            obs_in_j1_tilde = obs_in_j1(indicis_rest);

            n_j2_tilde = length(obs_in_j2_tilde);
            n_j1_tilde = length(obs_in_j1_tilde);

            log_p_k_k = log(EA_ratio) + 2*gammaln(para) - gammaln(2*para) + gammaln(2*para+n_j1) - gammaln(para+n_j1_tilde) - gammaln(para+n_j2_tilde);

            MATRIX_NEW                  = MATRIX;
            vector_new                  = vector;
            vector_new(obs_in_j2_tilde) = j2;
            MATRIX_NEW(i_node,:)        = vector_new;

            data = DATA_ALL{i_node};
            for i=1:k
                DATA{i_node}{i}     = data(:,vector==i);
                DATA_NEW{i_node}{i} = data(:,vector_new==i);
            end
            DATA_NEW{i_node}{k+1} = data(:,vector_new==k+1);

            local_score_new = COMPUTE_LOCAL_LOG_SCORE(DATA_NEW, DAG, MATRIX_NEW, i_node, mue_0, Cov_mat, nue_var, lambda_snr_vec);
            local_score_old = COMPUTE_LOCAL_LOG_SCORE(DATA,     DAG, MATRIX,     i_node, mue_0, Cov_mat, nue_var, lambda_snr_vec);

            log_prior_ratio = compute_log_prior_allocation(MATRIX_NEW(i_node,:),k+1) - compute_log_prior_allocation(MATRIX(i_node,:),k);
            log_prior_ratio = log_prior_ratio + log(poisspdf(k+1,1)) - log(poisspdf(k,1));

            Acceptance_Probability = exp(local_score_new - local_score_old + log_prior_ratio + log_p_k_k);
            if (rand(1) < Acceptance_Probability)
                K_VEC(i_node) = k+1;
                MATRIX        = MATRIX_NEW;
                vector        = vector_new;

                u = randperm(k); u = u(1);
                indicis_j2 = find(vector==k);
                indicis_u  = find(vector==u);
                vector(indicis_j2) = u;
                vector(indicis_u)  = k;
                MATRIX(i_node,:) = vector;
            end

        else
            % ABSORPTION
            indicis = randperm(k); j1_tilde = indicis(1); j2_tilde = indicis(2);
            n_j1_tilde = length(find(vector==j1_tilde));
            n_j2_tilde = length(find(vector==j2_tilde));
            n_j1       = n_j1_tilde + n_j2_tilde;

            global lookup_table
            para = lookup_table(max([1,n_j1]));

            indicis_j2_tilde = find(vector==j2_tilde);
            MATRIX_NEW = MATRIX;
            vector     = MATRIX(i_node,:);
            vector_new = vector;
            vector_new(indicis_j2_tilde) = j1_tilde;

            log_p_k_k     = log(EA_ratio) + 2*gammaln(para) - gammaln(2*para) + gammaln(2*para+n_j1) - gammaln(para+n_j1_tilde) - gammaln(para + n_j2_tilde);
            log_p_k_k_inv = -log_p_k_k;

            if (k>=3)
                indicis_k             = find(vector_new==k);
                vector_new(indicis_k) = j2_tilde;
            else
                indicis_j1_in_vec_new = find(vector_new==j1_tilde);
                vector_new(indicis_j1_in_vec_new) = 1;
            end
            MATRIX_NEW(i_node,:) = vector_new;

            data = DATA_ALL{i_node};
            for i=1:(k-1)
                DATA{i_node}{i}     = data(:,vector==i);
                DATA_NEW{i_node}{i} = data(:,vector_new==i);
            end
            DATA{i_node}{k} = data(:,vector==k);

            local_score_new = COMPUTE_LOCAL_LOG_SCORE(DATA_NEW, DAG, MATRIX_NEW, i_node, mue_0, Cov_mat, nue_var, lambda_snr_vec);
            local_score_old = COMPUTE_LOCAL_LOG_SCORE(DATA,     DAG, MATRIX,     i_node, mue_0, Cov_mat, nue_var, lambda_snr_vec);

            log_prior_ratio = compute_log_prior_allocation(MATRIX_NEW(i_node,:),k-1) - compute_log_prior_allocation(MATRIX(i_node,:),k);
            log_prior_ratio = log_prior_ratio + log(poisspdf(k-1,1)) - log(poisspdf(k,1));

            Acceptance_Probability = exp(local_score_new - local_score_old + log_prior_ratio + log_p_k_k_inv);
            if (rand(1) < Acceptance_Probability)
                K_VEC(i_node) = k-1;
                MATRIX        = MATRIX_NEW;
            end
        end

    elseif(x<0.8)
        % ----- M1 move -----
        k = K_VEC(i_node); vector = MATRIX(i_node,:);
        if (k>1)
            indicis = randperm(k); j1 = indicis(1); j2 = indicis(2);
            p1 = betarnd(1,1);
            j1_and_j2 = find(vector==j1 | vector==j2);
            n_j1 = sum(vector==j1); n_j2 = sum(vector==j2);

            MATRIX_NEW = MATRIX;
            vector_new = vector;
            vector_new(j1_and_j2) = j1;
            u = rand(1,length(j1_and_j2));
            vector_new(j1_and_j2(u>p1)) = j2;

            n_j1_tilde = sum(vector_new==j1);
            n_j2_tilde = sum(vector_new==j2);
            MATRIX_NEW(i_node,:) = vector_new;

            data = DATA_ALL{i_node};
            for i=1:k
                DATA{i_node}{i}     = data(:,vector==i);
                DATA_NEW{i_node}{i} = data(:,vector_new==i);
            end

            local_score_new = COMPUTE_LOCAL_LOG_SCORE(DATA_NEW, DAG, MATRIX_NEW, i_node, mue_0, Cov_mat, nue_var, lambda_snr_vec);
            local_score_old = COMPUTE_LOCAL_LOG_SCORE(DATA,     DAG, MATRIX,     i_node, mue_0, Cov_mat, nue_var, lambda_snr_vec);

            log_prior_ratio = compute_log_prior_allocation(MATRIX_NEW(i_node,:),k) - compute_log_prior_allocation(MATRIX(i_node,:),k);
            log_p_M1        = gammaln(1+n_j1) + gammaln(1+n_j2) - gammaln(1+n_j1_tilde) - gammaln(1+n_j2_tilde);

            Acceptance_Probability = exp(local_score_new - local_score_old + log_prior_ratio + log_p_M1);
            if (rand(1) < Acceptance_Probability)
                MATRIX = MATRIX_NEW;
            end
        end

    elseif(x<0.9)
        % ----- M2 move -----
        k = K_VEC(i_node); vector = MATRIX(i_node,:);
        if (k>1)
            indicis = randperm(k); j1 = indicis(1); j2 = indicis(2);
            obs_in_j1 = find(vector==j1); n_j1 = length(obs_in_j1);
            obs_in_j2 = find(vector==j2); n_j2 = length(obs_in_j2);

            if (n_j1>0)
                m = randperm(n_j1); m = m(1);
                u = randperm(n_j1);
                obs_in_j1_sub = obs_in_j1(u(1:m));

                MATRIX_NEW = MATRIX;
                vector_new = vector;
                vector_new(obs_in_j1_sub) = j2;
                MATRIX_NEW(i_node,:) = vector_new;

                data = DATA_ALL{i_node};
                for i=1:k
                    DATA{i_node}{i}     = data(:,vector==i);
                    DATA_NEW{i_node}{i} = data(:,vector_new==i);
                end

                local_score_new = COMPUTE_LOCAL_LOG_SCORE(DATA_NEW, DAG, MATRIX_NEW, i_node, mue_0, Cov_mat, nue_var, lambda_snr_vec);
                local_score_old = COMPUTE_LOCAL_LOG_SCORE(DATA,     DAG, MATRIX,     i_node, mue_0, Cov_mat, nue_var, lambda_snr_vec);

                log_prior_ratio = compute_log_prior_allocation(MATRIX_NEW(i_node,:),k) - compute_log_prior_allocation(MATRIX(i_node,:),k);
                log_p_M2 = log(n_j1) - log(n_j2+m) + sum(log(1:n_j1)) + sum(log(1:n_j2))  ...
                           - sum(log(1:(n_j1-m))) - sum(log(1:(n_j2+m)));

                Acceptance_Probability = exp(local_score_new - local_score_old + log_prior_ratio + log_p_M2);
                if (rand(1) < Acceptance_Probability)
                    MATRIX = MATRIX_NEW;
                end
            end
        end

    else
        % ----- GS move -----
        k = K_VEC(i_node); vector = MATRIX(i_node,:);
        if (k>1)
            log_vec_of_scores = zeros(1,k);
            n_obs_all = length(vector);
            index_obs = randperm(n_obs_all); index_obs = index_obs(1);

            for i=1:k
                vector_new = vector; vector_new(index_obs) = i;
                MATRIX_NEW = MATRIX; MATRIX_NEW(i_node,:) = vector_new;

                data = DATA_ALL{i_node};
                for j=1:k
                    DATA_test_i_j{i_node}{j} = data(:,vector_new==j);
                end
                local_score = COMPUTE_LOCAL_LOG_SCORE(DATA_test_i_j, DAG, MATRIX_NEW, i_node, mue_0, Cov_mat, nue_var, lambda_snr_vec);
                log_prior   = compute_log_prior_allocation(MATRIX_NEW(i_node,:),k);
                log_vec_of_scores(i) = local_score + log_prior;
            end

            log_vec_of_scores = log_vec_of_scores - max(log_vec_of_scores);
            cum_vec_normalised = cumsum(exp(log_vec_of_scores)/sum(exp(log_vec_of_scores)));
            u = rand;
            new_component_of_obs = find(cum_vec_normalised>=u,1,'first');

            vector(index_obs) = new_component_of_obs;
            MATRIX(i_node,:)  = vector;
            clear DATA_test_i_j
        end
    end
end

% ---- Update lambda_snr_vec and full log-score
DATA = [];
for node_i=1:n_nodes
    data = DATA_ALL{node_i};
    for component=1:max(MATRIX(node_i,:))
        DATA{node_i}{component} = data(:,MATRIX(node_i,:)==component);
    end
end

lambda_snr_vec  = UPDATE_LAMBDA_VEC_SIGMA(DATA, DAG, mue_0, Cov_mat, nue_var, lambda_snr_vec);
log_score       = COMPUTE_LOG_SCORE(DATA, DAG, MATRIX, K_VEC, mue_0, Cov_mat, nue_var, lambda_snr_vec);

end
end

% ==================== LOG-PRIORS & HELPERS ======================
function [log_prior] = compute_log_prior_allocation(vec,k_i)
ps = []; j  = 1;
ns = k_i * ones(1,1);
data = vec;
log_prior = score_local(j, ps, ns, data);
end

function score = score_local(j, ps, ns, data)
fam_sz = ns([ps j]);
data = [data(ps,:); data(j,:)];

P = prod(fam_sz);
indices = subv2ind(fam_sz,data');
counts = hist(indices, 1:P);

if length(fam_sz)==1
    counts=reshape(counts,[fam_sz 1]);
else
    counts=reshape(counts,fam_sz(:)');
end

s = size(counts);
p = (ndims(counts)<=2)& (s(1) == 1 || s(2) == 1);
if p
    ns = length(counts);
else
    ns = size(counts);
end

ns_ps = ns(1:end-1);
ns_self = ns(end);

if length(ns)==1
    prior=ones(ns,1);
else
    prior = ones(ns(:)');
end

prior  = reshape(prior(:), [prod(ns_ps) ns_self]);
counts = reshape(counts,  [prod(ns_ps) ns_self]);

LU = sum(gammaln(prior + counts) - gammaln(prior), 2);
alpha_ij = sum(prior, 2);
N_ij     = sum(counts, 2);
LV = gammaln(alpha_ij) - gammaln(alpha_ij + N_ij);
score = sum(LU + LV);
end

function ndx = subv2ind(siz, subv)
[ncases, ndims] = size(subv);
if all(siz==2)
  twos = pow2(0:ndims-1);
  ndx = ((subv-1) * twos(:)) + 1;
else
  cp = [1 cumprod(siz(1:end-1))']';
  ndx = (subv-1)*cp + 1;
end
end

% =================== LOG-SCORE (local/global) ===================
function [log_score] = COMPUTE_LOCAL_LOG_SCORE(DATA, DAG, MATRIX, i_node, mue_0, Cov_mat, nue_var, lambda_snr_vec)
global Prior
[~, m]= size(MATRIX);
log_prob_breaks = 0;
log_prob_graph =  Prior(length(find(DAG(:,i_node)))+1);

k_i = length(DATA{i_node});
parents = find(DAG(:,i_node));
lambda_snr  = lambda_snr_vec(i_node,1);

sum_log_det_Sigma_tilde = 0;
sum_Delta2              = 0;

Cov_sub = Cov_mat([1;parents+1],[1;parents+1]);

for component=1:k_i
    data = DATA{i_node}{component};
    [~, n_obs] =  size(data);
    if n_obs==0, continue; end

    X = [ones(1,n_obs); data(parents,:)];
    y = data(end,:)';

    mue_prior = mue_0([1;parents+1],1);
    m_tilde   = X'*mue_prior;

    % Sigma_tilde = I + lambda * X' * Cov_sub * X   (n_obs x n_obs, SPD)
    Sigma_tilde = eye(n_obs) + lambda_snr * (X'*(Cov_sub*X));
    % logdet with Cholesky
    sum_log_det_Sigma_tilde = sum_log_det_Sigma_tilde + logdet_spd(Sigma_tilde);

    % inv_Sigma_tilde  via Woodbury form solved stably
    % inv_Sigma_tilde = I - X' * inv( inv(lambda*Cov_sub) + X*X') * X
    A = (1/lambda_snr)*eye(size(Cov_sub)) + (X*X'); % SPD
    inv_middle = solve_spd(A, eye(size(A)));
    inv_Sigma_tilde = eye(n_obs) - X' * (inv_middle * X);

    diff = (y - m_tilde);
    sum_Delta2 = sum_Delta2 + diff' * inv_Sigma_tilde * diff;
end

sum_1 = gammaln((m+nue_var)/2) - gammaln(nue_var/2);
sum_2 = (nue_var/2)*log(nue_var) - (m/2)*log(pi) - 0.5 * sum_log_det_Sigma_tilde;
sum_3 = -(m+nue_var)/2 * log(nue_var+sum_Delta2);
log_score_i = sum_1 + sum_2 + sum_3;

log_score = log_prob_breaks + log_prob_graph + log_score_i;
end

function [log_score] = COMPUTE_LOG_SCORE(DATA, DAG, MATRIX, K_VEC, mue_0, Cov_mat, nue_var, lambda_snr_vec)
global Prior alpha_snr beta_snr

[n_nodes, m]= size(MATRIX);
log_prob_graph = 0;
log_prob_alloc = 0;
for node=1:n_nodes
    log_prob_graph = log_prob_graph + Prior(length(find(DAG(:,node)))+1);
    log_prob_alloc = log_prob_alloc + compute_log_prior_allocation(MATRIX(node,:),K_VEC(node)) + log(poisspdf(K_VEC(node),1));
end

log_prob_data = 0;
for i_node=1:n_nodes
    k_i = length(DATA{i_node});
    parents = find(DAG(:,i_node));
    lambda_snr  = lambda_snr_vec(i_node,1);

    sum_log_det_Sigma_tilde = 0;
    sum_Delta2              = 0;

    Cov_sub = Cov_mat([1;parents+1],[1;parents+1]);

    for component=1:k_i
        data = DATA{i_node}{component};
        [~, n_obs] =  size(data);
        if n_obs==0, continue; end

        X = [ones(1,n_obs); data(parents,:)];
        y = data(end,:)';

        mue_prior = mue_0([1;parents+1],1);
        m_tilde   = X'*mue_prior;

        Sigma_tilde = eye(n_obs) + lambda_snr * (X'*(Cov_sub*X));
        sum_log_det_Sigma_tilde = sum_log_det_Sigma_tilde + logdet_spd(Sigma_tilde);

        A = (1/lambda_snr)*eye(size(Cov_sub)) + (X*X'); % SPD
        inv_middle = solve_spd(A, eye(size(A)));
        inv_Sigma_tilde = eye(n_obs) - X' * (inv_middle * X);

        diff = (y - m_tilde);
        sum_Delta2 = sum_Delta2 + diff' * inv_Sigma_tilde * diff;
    end

    sum_1 = gammaln((m+nue_var)/2) - gammaln(nue_var/2);
    sum_2 = (nue_var/2)*log(nue_var) - (m/2)*log(pi) - 0.5 * sum_log_det_Sigma_tilde;
    sum_3 = -(m+nue_var)/2 * log(nue_var+sum_Delta2);

    log_prob_data = log_prob_data + (sum_1 + sum_2 + sum_3);
end

log_prob_lambda = 0;
for i_node=1:n_nodes
    log_prob_lambda = log_prob_lambda + log(gampdf(lambda_snr_vec(i_node,1),alpha_snr,(1/beta_snr)));
end

log_score = log_prob_alloc + log_prob_graph + log_prob_data + log_prob_lambda;
end

% ================== به‌روزرسانی lambda_snr_vec ==================
function [lambda_snr_vec] = UPDATE_LAMBDA_VEC_SIGMA(DATA, DAG, mue_0, Cov_mat, nue_var, lambda_snr_vec)
global alpha_snr beta_snr

n_nodes = length(DATA);

for i_node=1:n_nodes
    lambda_snr  = lambda_snr_vec(i_node,1);

    n_comps  = length(DATA{i_node});
    parents  = find(DAG(:,i_node));

    alpha_sigma = nue_var/2;
    beta_sigma  = nue_var/2;

    Cov_sub = Cov_mat([1;parents+1],[1;parents+1]);

    for component=1:n_comps
        data = DATA{i_node}{component};
        [~, n_obs] =  size(data);
        if n_obs==0, continue; end

        X = [ones(1,n_obs); data(parents,:)];
        y = data(end,:)';

        mue_prior = mue_0([1;parents+1],1);
        m_tilde   = X'*mue_prior;

        A = (1/lambda_snr)*eye(size(Cov_sub)) + (X*X'); % SPD
        inv_middle = solve_spd(A, eye(size(A)));
        inv_Sigma_tilde = eye(n_obs) - X' * (inv_middle * X);

        Delta2 = (y-m_tilde)'*inv_Sigma_tilde*(y-m_tilde);

        alpha_sigma = alpha_sigma + n_obs/2;
        beta_sigma  = beta_sigma  + Delta2/2;
    end

    inv_var_all = gamrnd(alpha_sigma,(1/beta_sigma));
    var_all     = 1/inv_var_all;

    alpha_snr_i = alpha_snr;
    beta_snr_i  = beta_snr;

    K_snr        = n_comps;
    card_parents = length(parents)+1;
    alpha_snr_i  = alpha_snr_i + (K_snr*card_parents)/2;

    for component=1:n_comps
        data = DATA{i_node}{component};
        [~, n_obs] =  size(data);
        if n_obs==0, continue; end

        X = [ones(1,n_obs); data(parents,:)];
        y = data(end,:)';

        mue_prior = mue_0([1;parents+1],1);

        Sigma_inv = (1/lambda_snr)*eye(size(Cov_sub)) + X*X';
        Sigma_inv = (Sigma_inv + Sigma_inv')/2; % symmetrize
        mue_apost = solve_spd(Sigma_inv, ( (1/lambda_snr)*mue_prior + X*y ));

        W_i = mvnrnd(mue_apost, var_all*inv_spd(Sigma_inv))';
        M_i = mue_prior;

        beta_snr_i = beta_snr_i + 0.5*inv_var_all * (W_i-M_i)'*inv_spd(eye(size(Cov_sub)))*(W_i-M_i);
    end

    inv_lambda_snr           = gamrnd(alpha_snr_i,(1/beta_snr_i));
    lambda_snr_vec(i_node,1) = 1/inv_lambda_snr;
end
end

% ===================== توابع عددی پایدار =======================
function L = chol_spd(A)
A = (A + A')/2;
eps_chol = 1e-10;
k = 0;
while true
    try
        L = chol(A + eps_chol*eye(size(A)),'lower');
        break
    catch
        eps_chol = eps_chol*10;
        k = k+1;
        if k>6
            % به‌عنوان آخرین راه‌حل
            L = chol(A + (eps_chol*eye(size(A))),'lower');
            break
        end
    end
end
end

function X = solve_spd(A,B)
% حل A*X = B برای SPD با Cholesky
L = chol_spd(A);
Y = L\B;
X = L'\Y;
end

function Ainv = inv_spd(A)
% وارون پایدار برای SPD (صرفاً اگر لازم شد)
I = eye(size(A));
Ainv = solve_spd(A,I);
end

function val = logdet_spd(A)
L = chol_spd(A);
val = 2*sum(log(diag(L)));
end
