function Results = cpBGe_full_two(data_on, data_off, steps, step_iterations, lambda_snr, nue_var, K_VEC)
% cpBGe_full.m  —  یکپارچه‌سازی استنتاج (PROC_cpBGe / PROC_cpBGe_2 / START / MCMC / UPDATE / SCORES)
% استفاده:
% Results = cpBGe_full(data_on, data_off, steps, step_iterations, lambda_snr, nue_var, K_VEC);

    % اگر هر دو دیتاست داده شده باشند، نسخه‌ی دو-حالته اجرا می‌شود
    if nargin >= 2 && ~isempty(data_off)
        Results = PROC_cpBGe_2(data_on, data_off, steps, step_iterations, lambda_snr, nue_var, K_VEC);
    else
        % نسخه‌ی تک‌حالته (در صورت نیاز)
        MATRIX = [];
        Results = PROC_cpBGe(data_on, steps, step_iterations, lambda_snr, nue_var, MATRIX, K_VEC);
    end
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [Run] = PROC_cpBGe(data, steps, step_iterations, lambda_snr, nue_var, MATRIX, K_VEC)

    global DATA_ALL;
    [DATA_ALL] = SHIFT_DATA(data);

    [n_nodes,n_obs] = size(DATA_ALL{1});
    n_nodes = n_nodes - 1;

    global Prior;               % توزیع پیشین درجه‌ی والدها
    Prior = zeros(n_nodes+1,1); % (در صورت نیاز قابل تغییر است)

    %--------------------------- Lookup table (ایمن) -----------------------
    global lookup_table;
    p_0 = 0.2;
    lookup_table = zeros(1,n_obs); % پیش‌اختصاص
    for n = 1:n_obs
        try
            f = @(para) exp(gammaln(2*para) - gammaln(para) + ...
                            gammaln(para+n) - gammaln((2*para)+n)) - p_0/2;
            z = fzero(f,[0.1,50]);            % فقط روی بازه مثبت
            lookup_table(n) = max(z,2);       % حداقل 2
        catch
            lookup_table(n) = 2;              % پیش‌فرض امن
        end
    end
    %---------------------------------------------------------------------

    kmax = 10;
    DAG  = zeros(n_nodes,n_nodes);
    n_plus = n_nodes+1;
    mue_0   = zeros(n_plus,1);
    Cov_mat = eye(n_plus);
    lambda_snr_vec  = lambda_snr  * ones(n_nodes,1);

    % اگر MATRIX خالی بود، از K_VEC یک ماتریس تخصیص اولیه ۱یی بسازیم
    if isempty(MATRIX)
        [~,T] = size(DATA_ALL{1});
        MATRIX = ones(n_nodes, T);
    end

    % مقداردهی اولیه Run
    Run = INITIALISE_cpBGe(DATA_ALL, DAG, steps, mue_0, Cov_mat, nue_var, lambda_snr_vec, MATRIX, K_VEC);

    % استارت MCMC
    Run = START_cpBGe(DATA_ALL, steps, step_iterations, mue_0, Cov_mat, Run, nue_var, kmax);
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [Run] = PROC_cpBGe_2(data_1, data_2, steps, step_iterations, lambda_snr, nue_var, K_VEC)

    [n_nodes,m1] = size(data_1);
    [n_nodes,m2] = size(data_2);

    global DATA_ALL;
    [DATA_1] = SHIFT_DATA(data_1);
    [DATA_2] = SHIFT_DATA(data_2);

    for node=1:n_nodes
        DATA_ALL{node} = [DATA_1{node},DATA_2{node}];
    end

    MATRIX = ones(n_nodes,m1+m2-2);

    [n_nodes,n_obs] = size(DATA_ALL{1});
    n_nodes = n_nodes - 1;

    global Prior;
    Prior = zeros(n_nodes+1,1);

    %--------------------------- Lookup table (ایمن) -----------------------
    global lookup_table;
    p_0 = 0.2;
    lookup_table = zeros(1,n_obs);
    for n = 1:n_obs
        try
            f = @(para) exp(gammaln(2*para) - gammaln(para) + ...
                            gammaln(para+n) - gammaln((2*para)+n)) - p_0/2;
            z = fzero(f,[0.1,50]);
            lookup_table(n) = max(z,2);
        catch
            lookup_table(n) = 2;
        end
    end
    %---------------------------------------------------------------------

    kmax = 10;
    DAG  = zeros(n_nodes,n_nodes);
    n_plus = n_nodes+1;
    mue_0   = zeros(n_plus,1);
    Cov_mat = eye(n_plus);
    lambda_snr_vec  = lambda_snr  * ones(n_nodes,1);

    % مقداردهی اولیه Run
    Run = INITIALISE_cpBGe(DATA_ALL, DAG, steps, mue_0, Cov_mat, nue_var, lambda_snr_vec, MATRIX, K_VEC);

    % استارت MCMC
    Run = START_cpBGe(DATA_ALL, steps, step_iterations, mue_0, Cov_mat, Run, nue_var, kmax);
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [DATA_SHIFTED] = SHIFT_DATA(data)
    [n, t] = size(data);
    n_plus = n+1; % اندازه‌ی ماتریس کوواریانس (n+1)x(n+1)

    DATA_SHIFTED = cell(1,n);
    for node_i=1:n
        obs                  = 1:(t-1);
        data_new             = zeros(n_plus,t-1);
        data_new(1:n,obs)    = data(1:n,1:(t-1));
        data_new(n+1,obs)    = data(node_i,2:t);
        DATA_SHIFTED{node_i} = data_new;
    end
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function Run = INITIALISE_cpBGe(DATA_ALL, DAG, steps, mue_0, Cov_mat, nue_var, lambda_snr_vec, MATRIX, K_VEC)
% ساختار Run را مقداردهی می‌کند و نمره‌ی اولیه را می‌سازد

    % ساخت DATA (لیست کامپوننت‌های هر نود بر اساس MATRIX)
    n_nodes = size(DAG,1);
    DATA = cell(1,n_nodes);
    for node_i=1:n_nodes
        data = DATA_ALL{node_i};
        k_i  = max(MATRIX(node_i,:));
        for component=1:k_i
            DATA{node_i}{component} = data(:,find(MATRIX(node_i,:)==component));
        end
    end

    % نمره‌ی اولیه
    log_score = COMPUTE_LOG_SCORE(DATA, DAG, MATRIX, K_VEC, mue_0, Cov_mat, nue_var, lambda_snr_vec);

    % پر کردن Run
    Run.dag{1}            = DAG;
    Run.matrix{1}         = MATRIX;
    Run.K_VEC{1}          = K_VEC;
    Run.Log_Scores(1,1)   = log_score;
    Run.steps(1,1)        = 1;
    Run.lambda_snr_vec{1} = lambda_snr_vec;
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [Run] = START_cpBGe(DATA_ALL, steps, step_iterations, mue_0, Cov_mat, Run, nue_var, kmax)

    fan_in = 3;

    last            = Run.steps(1);
    DAG             = Run.dag{last};
    MATRIX          = Run.matrix{last};
    K_VEC           = Run.K_VEC{last};
    log_score       = Run.Log_Scores(last);
    lambda_snr_vec  = Run.lambda_snr_vec{last};

    fprintf('\n###########################################################\n')
    fprintf('The new HMM DBN MCMC simulation has been started \n')
    fprintf('###########################################################\n')
    fprintf('Log-likelihood-value of the initial graph: %1.5f \n',log_score)
    fprintf('###########################################################\n\n')

    Counter = 1;
    for i = last:steps
        [DAG, log_score, MATRIX, K_VEC, lambda_snr_vec, nue_var] = ...
            MCMC_INNER(step_iterations, DAG, fan_in, log_score, MATRIX, K_VEC, ...
                       DATA_ALL, mue_0, Cov_mat, nue_var, lambda_snr_vec, kmax);
            % -------- اینجا ذخیره‌ی مقادیر Trace --------
        Trace.log_score(i)  = log_score;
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
    end
    %%%%%%%%%%%%% Post-processing: edge posterior %%%%%%%%%%%%%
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
        % در صورت هر خطای غیرمنتظره، خالی بگذار
        Run.edge_post = [];
    end
    %%%%%%%%%%%%% End post-processing %%%%%%%%%%%%%

end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [DAG, log_score, MATRIX, K_VEC, lambda_snr_vec, nue_var] = ...
    MCMC_INNER(step_iterations, DAG, fan_in, log_score, MATRIX, K_VEC, ...
               DATA_ALL, mue_0, Cov_mat, nue_var, lambda_snr_vec, kmax)

    [n_parents, n_nodes] = size(DAG);

    for t=1:step_iterations
        for i_node=1:n_nodes

            clear DATA; clear DATA_NEW;
            DATA = []; DATA_NEW = [];

            x = rand(1);

            if (x<0.5)
                y = rand(1);

                if (y<0.5) % ADD/DEL
                    child_node    = i_node;
                    old_parents   = DAG(:,child_node);
                    new_parents   = old_parents;
                    parents_card_old = sum(old_parents);
                    parents_indicis_old = find(old_parents);

                    if (parents_card_old<fan_in)
                        neighbours_old = n_parents-1;
                        indicis = randperm(n_parents);
                        x = indicis(1);
                        if (x==child_node), x = indicis(2); end
                        parent_index = x;
                        new_parents(parent_index,1) = 1 - new_parents(parent_index,1);
                    else
                        x = randperm(fan_in); x = x(1);
                        parent_index = parents_indicis_old(x);
                        new_parents(parent_index,1) = 0;
                        neighbours_old = parents_card_old;
                    end

                    parents_card_new = sum(new_parents);
                    if (parents_card_new<fan_in), neighbours_new = n_parents-1;
                    else, neighbours_new = parents_card_new; end

                    DAG_NEW = DAG; DAG_NEW(:,child_node) = new_parents;

                    data = DATA_ALL{child_node};
                    k_i  = max(MATRIX(child_node,:));
                    for component=1:k_i
                        DATA{child_node}{component} = data(:,find(MATRIX(child_node,:)==component));
                    end

                    local_score_new = COMPUTE_LOCAL_LOG_SCORE(DATA, DAG_NEW, MATRIX, child_node, mue_0, Cov_mat, nue_var, lambda_snr_vec);
                    local_score_old = COMPUTE_LOCAL_LOG_SCORE(DATA, DAG,     MATRIX, child_node, mue_0, Cov_mat, nue_var, lambda_snr_vec);

                    A = exp(local_score_new - local_score_old + log(neighbours_old) - log(neighbours_new));
                    u = rand(1);
                    if (u<A)
                        DAG = DAG_NEW;
                        log_score = log_score + local_score_new - local_score_old;
                    end
                    clear DATA;

                else % EXCHANGE
                    child_node    = i_node;
                    old_parents   = find(DAG(:,child_node));
                    parents_card_old = length(old_parents);

                    if (parents_card_old==0)
                        % هیچ کاری نکن
                    else
                        DAG_NEW = DAG;
                        indicis = randperm(parents_card_old); index = indicis(1);
                        parent_old_index = old_parents(index);

                        candidate_parents = find(DAG(:,child_node)==0);
                        candidates_card   = length(candidate_parents);
                        indicis = randperm(candidates_card); index = indicis(1);
                        parent_new_index = candidate_parents(index);
                        if(parent_new_index==child_node)
                            index = indicis(2);
                            parent_new_index = candidate_parents(index);
                        end

                        DAG_NEW(parent_old_index,child_node) = 0;
                        DAG_NEW(parent_new_index,child_node) = 1;

                        data = DATA_ALL{child_node};
                        k_i  = max(MATRIX(child_node,:));
                        for component=1:k_i
                            DATA{child_node}{component} = data(:,find(MATRIX(child_node,:)==component));
                        end

                        local_score_new = COMPUTE_LOCAL_LOG_SCORE(DATA, DAG_NEW, MATRIX, child_node, mue_0, Cov_mat, nue_var, lambda_snr_vec);
                        local_score_old = COMPUTE_LOCAL_LOG_SCORE(DATA, DAG,     MATRIX, child_node, mue_0, Cov_mat, nue_var, lambda_snr_vec);

                        A = exp(local_score_new - local_score_old);
                        u = rand(1);
                        if (u<A)
                            DAG = DAG_NEW;
                            log_score = log_score + local_score_new - local_score_old;
                        end
                        clear DATA;
                    end
                end

            elseif(x<0.7)
                % -------- AE (Absorb/Eject) ----------
                k      = K_VEC(i_node);
                vector = MATRIX(i_node,:);

                if(k==1)
                    EJECTION = 1; EA_ratio = 1/2;
                elseif(k==kmax)
                    EJECTION = 0; EA_ratio = 2;
                else
                    u = rand(1); EA_ratio = 1;
                    if(u>0.5), EJECTION = 1; else, EJECTION = 0; end
                end
                if(EJECTION==0 && k==2), EA_ratio = 1/2;
                elseif (EJECTION==1 && k==kmax-1), EA_ratio = 2; end

                if (EJECTION==1)
                    indicis = randperm(k); j1 = indicis(1); j2 = k+1;
                    obs_in_j1 = find(vector==j1); n_j1 = length(obs_in_j1);

                    global lookup_table; para = lookup_table(max([1,n_j1]));
                    pE = betarnd(para,para);

                    u = rand(1,n_j1);
                    indicis_out  = find(u(1,:)<=pE);
                    indicis_rest = find(u(1,:)> pE);

                    obs_in_j2_tilde = obs_in_j1(indicis_out);
                    obs_in_j1_tilde = obs_in_j1(indicis_rest);

                    n_j2_tilde = length(obs_in_j2_tilde);
                    n_j1_tilde = length(obs_in_j1_tilde);

                    log_p_k_k = log(EA_ratio) + 2*gammaln(para) - gammaln(2*para) + ...
                                gammaln(2*para+n_j1) - gammaln(para+n_j1_tilde) - gammaln(para+n_j2_tilde);

                    MATRIX_NEW           = MATRIX;
                    vector_new           = vector;
                    vector_new(obs_in_j2_tilde) = j2;
                    MATRIX_NEW(i_node,:) = vector_new;

                    data = DATA_ALL{i_node};
                    for i=1:k
                        DATA{i_node}{i}     = data(:,find(vector==i));
                        DATA_NEW{i_node}{i} = data(:,find(vector_new==i));
                    end
                    DATA_NEW{i_node}{k+1} = data(:,find(vector_new==k+1));

                    local_score_new = COMPUTE_LOCAL_LOG_SCORE(DATA_NEW, DAG, MATRIX_NEW, i_node, mue_0, Cov_mat, nue_var, lambda_snr_vec);
                    local_score_old = COMPUTE_LOCAL_LOG_SCORE(DATA,     DAG, MATRIX,     i_node, mue_0, Cov_mat, nue_var, lambda_snr_vec);

                    log_prior_ratio = compute_log_prior_allocation(MATRIX_NEW(i_node,:),k+1) - ...
                                      compute_log_prior_allocation(MATRIX(i_node,:),k);
                    log_prior_ratio = log_prior_ratio + log(poisspdf(k+1,1)) - log(poisspdf(k,1));

                    clear DATA; clear DATA_NEW; DATA=[]; DATA_NEW=[];
                    Acceptance_Probability = exp(local_score_new - local_score_old + log_prior_ratio + log_p_k_k);

                    u = rand(1);
                    if (u<Acceptance_Probability)
                        K_VEC(i_node) = k+1;
                        MATRIX        = MATRIX_NEW;
                        vector        = vector_new;

                        u = randperm(k); u = u(1);
                        indicis_j2 = find(vector==k);
                        indicis_u  = find(vector==u);
                        vector(indicis_j2) = u;
                        vector(indicis_u)  = k;
                        MATRIX(i_node,:)   = vector;
                    end

                else
                    % -------- ABSORPTION -----------
                    indicis   = randperm(k);
                    j1_tilde  = indicis(1);
                    j2_tilde  = indicis(2);

                    n_j1_tilde = length(find(vector==j1_tilde));
                    n_j2_tilde = length(find(vector==j2_tilde));
                    n_j1       = n_j1_tilde + n_j2_tilde;

                    global lookup_table; para = lookup_table(max([1,n_j1]));

                    indicis_j2_tilde = find(vector==j2_tilde);

                    MATRIX_NEW = MATRIX;
                    vector     = MATRIX(i_node,:);
                    vector_new = vector;
                    vector_new(indicis_j2_tilde) = j1_tilde;

                    data = DATA_ALL{i_node};

                    log_p_k_k = log(EA_ratio) + 2*gammaln(para) - gammaln(2*para) + ...
                                gammaln(2*para+n_j1) - gammaln(para+n_j1_tilde) - gammaln(para + n_j2_tilde);
                    log_p_k_k_inv = -log_p_k_k;

                    if (k>=3)
                        indicis_k = find(vector_new==k);
                        vector_new(indicis_k) = j2_tilde;
                    else
                        indicis_j1_in_vec_new = find(vector_new==j1_tilde);
                        vector_new(indicis_j1_in_vec_new) = 1;
                    end

                    MATRIX_NEW(i_node,:) = vector_new;

                    for i=1:(k-1)
                        DATA{i_node}{i}     = data(:,find(vector==i));
                        DATA_NEW{i_node}{i} = data(:,find(vector_new==i));
                    end
                    DATA{i_node}{k} = data(:,find(vector==k));

                    local_score_new = COMPUTE_LOCAL_LOG_SCORE(DATA_NEW, DAG, MATRIX_NEW, i_node, mue_0, Cov_mat, nue_var, lambda_snr_vec);
                    local_score_old = COMPUTE_LOCAL_LOG_SCORE(DATA,     DAG, MATRIX,     i_node, mue_0, Cov_mat, nue_var, lambda_snr_vec);

                    log_prior_ratio = compute_log_prior_allocation(MATRIX_NEW(i_node,:),k-1) - ...
                                      compute_log_prior_allocation(MATRIX(i_node,:),k);
                    log_prior_ratio = log_prior_ratio + log(poisspdf(k-1,1)) - log(poisspdf(k,1));

                    clear DATA; clear DATA_NEW; DATA=[]; DATA_NEW=[];
                    Acceptance_Probability = exp(local_score_new - local_score_old + log_prior_ratio + log_p_k_k_inv);

                    u = rand(1);
                    if (u<Acceptance_Probability)
                        K_VEC(i_node) = k-1;
                        MATRIX        = MATRIX_NEW;
                    end
                end

            elseif(x<0.8)
                % -------- M1 ----------
                k = K_VEC(i_node);
                vector = MATRIX(i_node,:);
                if (k>1)
                    indicis = randperm(k); j1 = indicis(1); j2 = indicis(2);
                    p1 = betarnd(1,1);

                    j1_and_j2 = find(vector==j1 | vector==j2);
                    n_j1 = length(find(vector==j1));
                    n_j2 = length(find(vector==j2));

                    MATRIX_NEW = MATRIX;
                    vector_new = vector;
                    vector_new(j1_and_j2) = j1;

                    u = rand(1,length(j1_and_j2));
                    vector_new(j1_and_j2(find(u(1,:)>p1))) = j2;

                    n_j1_tilde = length(find(vector_new==j1));
                    n_j2_tilde = length(find(vector_new==j2));

                    MATRIX_NEW(i_node,:) = vector_new;

                    data = DATA_ALL{i_node};
                    for i=1:k
                        DATA{i_node}{i}     = data(:,find(vector==i));
                        DATA_NEW{i_node}{i} = data(:,find(vector_new==i));
                    end

                    local_score_new = COMPUTE_LOCAL_LOG_SCORE(DATA_NEW, DAG, MATRIX_NEW, i_node, mue_0, Cov_mat, nue_var, lambda_snr_vec);
                    local_score_old = COMPUTE_LOCAL_LOG_SCORE(DATA,     DAG, MATRIX,     i_node, mue_0, Cov_mat, nue_var, lambda_snr_vec);

                    log_prior_ratio = compute_log_prior_allocation(MATRIX_NEW(i_node,:),k) - ...
                                      compute_log_prior_allocation(MATRIX(i_node,:),k);

                    log_p_M1 = gammaln(1+n_j1) + gammaln(1+n_j2) - gammaln(1+n_j1_tilde) - gammaln(1+n_j2_tilde);

                    clear DATA; clear DATA_NEW; DATA=[]; DATA_NEW=[];
                    Acceptance_Probability = exp(local_score_new - local_score_old + log_prior_ratio + log_p_M1);

                    u = rand(1);
                    if (u<Acceptance_Probability)
                        MATRIX = MATRIX_NEW;
                    end
                end

            elseif(x<0.9)
                % -------- M2 ----------
                k = K_VEC(i_node);
                vector = MATRIX(i_node,:);
                if (k>1)
                    indicis = randperm(k); j1 = indicis(1); j2 = indicis(2);

                    obs_in_j1 = find(vector==j1); n_j1 = length(obs_in_j1);
                    obs_in_j2 = find(vector==j2); n_j2 = length(obs_in_j2);

                    if (n_j1>0)
                        u = randperm(n_j1);
                        m = u(1);
                        u = randperm(n_j1);
                        obs_in_j1_sub = obs_in_j1(u(1:m));

                        MATRIX_NEW = MATRIX;
                        vector_new = vector;
                        vector_new(obs_in_j1_sub) = j2;

                        MATRIX_NEW(i_node,:) = vector_new;

                        data = DATA_ALL{i_node};
                        for i=1:k
                            DATA{i_node}{i}     = data(:,find(vector==i));
                            DATA_NEW{i_node}{i} = data(:,find(vector_new==i));
                        end

                        local_score_new = COMPUTE_LOCAL_LOG_SCORE(DATA_NEW, DAG, MATRIX_NEW, i_node, mue_0, Cov_mat, nue_var, lambda_snr_vec);
                        local_score_old = COMPUTE_LOCAL_LOG_SCORE(DATA,     DAG, MATRIX,     i_node, mue_0, Cov_mat, nue_var, lambda_snr_vec);

                        log_prior_ratio = compute_log_prior_allocation(MATRIX_NEW(i_node,:),k) - ...
                                          compute_log_prior_allocation(MATRIX(i_node,:),k);

                        log_p_M2 = log(n_j1) - log(n_j2+m) + sum(log(1:n_j1)) + sum(log(1:n_j2))  ...
                                   - sum(log(1:(n_j1-m))) - sum(log(1:(n_j2+m)));

                        clear DATA; clear DATA_NEW; DATA=[]; DATA_NEW=[];
                        Acceptance_Probability = exp(local_score_new - local_score_old + log_prior_ratio + log_p_M2);

                        u = rand(1);
                        if (u<Acceptance_Probability)
                            MATRIX = MATRIX_NEW;
                        end
                    end
                end

            else
                % -------- GS (Gibbs) ----------
                k = K_VEC(i_node);
                vector = MATRIX(i_node,:);

                if (k>1)
                    log_vec_of_scores = zeros(1,k);
                    n_obs_all = length(vector);
                    indicis    = randperm(n_obs_all);
                    index_obs  = indicis(1);

                    for i=1:k
                        vector_new              = vector;
                        vector_new(1,index_obs) = i;

                        MATRIX_NEW = MATRIX;
                        MATRIX_NEW(i_node,:) = vector_new;

                        data = DATA_ALL{i_node};
                        for j=1:k
                            indicis_test_i_j         = find(vector_new(1,:)==j);
                            DATA_test_i_j{i_node}{j} = data(:,indicis_test_i_j);
                        end

                        local_score = COMPUTE_LOCAL_LOG_SCORE(DATA_test_i_j, DAG, MATRIX_NEW, i_node, mue_0, Cov_mat, nue_var, lambda_snr_vec);
                        log_prior   = compute_log_prior_allocation(MATRIX_NEW(i_node,:),k);
                        log_vec_of_scores(1,i) = local_score + log_prior;
                    end

                    log_vec_of_scores_mod = log_vec_of_scores - max(log_vec_of_scores);
                    cum_vec_normalised    = cumsum(exp(log_vec_of_scores_mod)/sum(exp(log_vec_of_scores_mod)));

                    u = rand;
                    new_component_of_obs = find(cum_vec_normalised>=u);

                    vector(1,index_obs) = new_component_of_obs(1);
                    MATRIX(i_node,:)    = vector;

                    DATA_test_i_j = []; clear DATA_test_i_j;
                end
            end
        end

        % ----------------- به‌روزرسانی lambda_snr_vec --------------------
        clear DATA; DATA = [];
        for node_i=1:n_nodes
            data = DATA_ALL{node_i};
            for component=1:max(MATRIX(node_i,:))
                DATA{node_i}{component} = data(:,find(MATRIX(node_i,:)==component));
            end
        end

        lambda_snr_vec  = UPDATE_LAMBDA_VEC_SIGMA(DATA, DAG, mue_0, Cov_mat, nue_var, lambda_snr_vec);
        log_score       = COMPUTE_LOG_SCORE(DATA, DAG, MATRIX, K_VEC, mue_0, Cov_mat, nue_var, lambda_snr_vec);
    end
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [log_prior] = compute_log_prior_allocation(vec,k_i)
    ps = 1; j  = 2;
    ns = k_i * ones(1,2);
    data = [vec(1:(end-1)); vec(2:end)];
    log_prior = score_local(j, ps, ns, data);
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function score = score_local(j, ps, ns, data)

    fam_sz = ns([ps j]);
    data   = [data(ps,:); data(j,:)];

    P = prod(fam_sz);
    indices = subv2ind(fam_sz,data');
    counts  = hist(indices, 1:P);

    if length(fam_sz)==1
        counts=reshape(counts,[fam_sz 1]);
    else
        counts=reshape(counts,fam_sz(:)');
    end

    s = size(counts);
    p = (ndims(counts)<=2)& (s(1) == 1 | s(2) == 1);

    if p
        ns = length(counts);
    else
        ns = size(counts);
    end

    ns_ps   = ns(1:end-1);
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

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function ndx = subv2ind(siz, subv)
    [ncases, ndims] = size(subv);
    if all(siz==2)
        twos = pow2(0:ndims-1);
        ndx = ((subv-1) * twos(:)) + 1;
    else
        cp  = [1 cumprod(siz(1:end-1))']';
        ndx = (subv-1)*cp + 1;
    end
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [log_score] = COMPUTE_LOCAL_LOG_SCORE(DATA, DAG, MATRIX, i_node, mue_0, Cov_mat, nue_var, lambda_snr_vec)

    global Prior;

    [~, m]= size(MATRIX);

    log_prob_breaks = 0;
    log_prob_graph  = Prior(length(find(DAG(:,i_node)))+1);

    k_i     = length(DATA{i_node}); 
    parents = find(DAG(:,i_node));

    lambda_snr  = lambda_snr_vec(i_node,1);

    sum_log_det_Sigma_tilde = 0;
    sum_Delta2              = 0;

    for component=1:k_i
        data = DATA{i_node}{component};
        [~, n_obs] =  size(data);

        if(n_obs>0)
            X = [ones(1,n_obs);data(parents,:)];
            y = data(end,:)';

            lambda   = lambda_snr;
            mue_prior = mue_0([1;parents+1],1);

            m_tilde = X'*mue_prior;

            Sigma_tilde = eye(n_obs) + lambda*X'*Cov_mat([1;parents+1],[1;parents+1])*X;
            inv_Sigma_tilde = eye(n_obs) - X'*inv(inv(lambda*Cov_mat([1;parents+1],[1;parents+1]))+X*X')*X;

            sum_Delta2 = sum_Delta2 + (y-m_tilde)'*inv_Sigma_tilde*(y-m_tilde);
            sum_log_det_Sigma_tilde = sum_log_det_Sigma_tilde + log(det(Sigma_tilde));
        end
    end

    sum_1 = gammaln((m+nue_var)/2) - gammaln(nue_var/2);
    sum_2 = (nue_var/2)*log(nue_var) - (m/2)*log(pi) - 0.5 * sum_log_det_Sigma_tilde;
    sum_3 = -(m+nue_var)/2 * log(nue_var+sum_Delta2);

    log_score_i = sum_1 + sum_2 + sum_3;

    log_score = log_prob_breaks + log_prob_graph + log_score_i;
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [log_score] = COMPUTE_LOG_SCORE(DATA, DAG, MATRIX, K_VEC, mue_0, Cov_mat, nue_var, lambda_snr_vec)

    global Prior;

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

        for component=1:k_i
            data = DATA{i_node}{component};
            [~, n_obs] =  size(data);

            if(n_obs>0)
                X = [ones(1,n_obs);data(parents,:)];
                y = data(end,:)';

                lambda    = lambda_snr;
                mue_prior = mue_0([1;parents+1],1);

                m_tilde = X'*mue_prior;

                Sigma_tilde = eye(n_obs) + lambda*X'*Cov_mat([1;parents+1],[1;parents+1])*X;
                inv_Sigma_tilde = eye(n_obs) - X'*inv(inv(lambda*Cov_mat([1;parents+1],[1;parents+1]))+X*X')*X;

                sum_Delta2 = sum_Delta2 + (y-m_tilde)'*inv_Sigma_tilde*(y-m_tilde);
                sum_log_det_Sigma_tilde = sum_log_det_Sigma_tilde + log(det(Sigma_tilde));
            end
        end

        sum_1 = gammaln((m+nue_var)/2) - gammaln(nue_var/2);
        sum_2 = (nue_var/2)*log(nue_var) - (m/2)*log(pi) - 0.5 * sum_log_det_Sigma_tilde;
        sum_3 = -(m+nue_var)/2 * log(nue_var+sum_Delta2);

        log_score_i = sum_1 + sum_2 + sum_3;
        log_prob_data = log_prob_data + log_score_i;
    end

    global alpha_snr;
    global beta_snr;

    if isempty(alpha_snr), alpha_snr = 2; end
    if isempty(beta_snr),  beta_snr  = 2; end

    log_prob_lambda = 0;
    for i_node=1:n_nodes
        log_prob_lambda_snr_i  = log(gampdf(lambda_snr_vec(i_node,1),alpha_snr,(1/beta_snr)));
        log_prob_lambda        = log_prob_lambda + log_prob_lambda_snr_i;
    end

    log_score = log_prob_alloc + log_prob_graph + log_prob_data + log_prob_lambda;
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [lambda_snr_vec] = UPDATE_LAMBDA_VEC_SIGMA(DATA, DAG, mue_0, Cov_mat, nue_var, lambda_snr_vec)

    global alpha_snr;
    global beta_snr;

    if isempty(alpha_snr), alpha_snr = 2; end
    if isempty(beta_snr),  beta_snr  = 2; end

    n_nodes = length(DATA);

    for i_node=1:n_nodes

        lambda_snr  = lambda_snr_vec(i_node,1);

        n_comps  = length(DATA{i_node});
        parents  = find(DAG(:,i_node));

        alpha_sigma = nue_var/2;
        beta_sigma  = nue_var/2;

        for component=1:n_comps
            data = DATA{i_node}{component};
            [~, n_obs] =  size(data);

            X = [ones(1,n_obs);data(parents,:)];
            y = data(end,:)';

            mue_prior = mue_0([1;parents+1],1);

            inv_Sigma_tilde = eye(n_obs) - X'*inv(inv(lambda_snr*Cov_mat([1;parents+1],[1;parents+1]))+X*X')*X;

            Delta2      = (y-mue_prior(1) - (X'*mue_prior - mue_prior(1)))' * inv_Sigma_tilde * (y - (X'*mue_prior));
            % نسخه‌ی اصلی شما: Delta2 = (y-m_tilde)'*inv_Sigma_tilde*(y-m_tilde);
            % برای سازگاری دقیق با کد شما، از فرم اصلی استفاده می‌کنیم:
            m_tilde     = X'*mue_prior;
            Delta2      = (y-m_tilde)'*inv_Sigma_tilde*(y-m_tilde);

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

            X = [ones(1,n_obs);data(parents,:)];
            y = data(end,:)';

            mue_prior = mue_0([1;parents+1],1);

            Sigma_inv = inv(lambda_snr*Cov_mat([1;parents+1],[1;parents+1])) + X*X';
            mue_apost = inv(Sigma_inv)*(inv(lambda_snr*Cov_mat([1;parents+1],[1;parents+1]))*mue_prior+X*y);

            W_i = mvnrnd(mue_apost,var_all*inv(Sigma_inv))';
            M_i = mue_prior;

            beta_snr_i = beta_snr_i + 0.5*inv_var_all*(W_i-M_i)'*inv(Cov_mat([1;parents+1],[1;parents+1]))*(W_i-M_i);
        end

        inv_lambda_snr           = gamrnd(alpha_snr_i,(1/beta_snr_i));
        lambda_snr_vec(i_node,1) = (1/inv_lambda_snr);
    end
end
