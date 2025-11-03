
function SCRIPT_SCORES()

% Load the two mTOR data matrices

load('data_mTOR_1','data_mTOR_1') % 11-by-10
load('data_mTOR_2','data_mTOR_2') % 11-by-10

% Merge the two data sets 

data = [data_mTOR_1,data_mTOR_2]; % 11-by-20

% and zscore standardize (so that rows have mean 0 and variance 1)

data = zscore(data')';

% Then separate the data again:

data_mTOR_1 = data(:,1:10);
data_mTOR_2 = data(:,11:20);


% Both data matrices are 11-by-10 matrices 
% 11 phosporylation sites (rows = phosphorylation sites)
% have been measured at 10 non-equidistant time points (columns = time points)


% The proteins and phosporylation sites are
% 01. IR-beta at pY1146	 (insulin receptor beta)
% 02. IRS1    at pS636	 (insulin receptor substrate 1)
% 03. AMPK    at pT172	 (AMP-dependent protein kinase)
% 04. TSC2    at pS1387	 (tuberous sclerosis 2 protein)
% 05. AKT     at pT308	 (protein kinase B)
% 06. AKT     at pS473	 (protein kinase B)
% 07. mTOR    at pS2448	 (mammalian target of rapamycin)
% 08. mTOR    at pS2481	 (mammalian target of rapamycin)
% 09. p70-S6K at pT389	 (ribosomal protein S6 kinase beta-1)
% 10. PRAS40  at pS183	 (proline-rich AKT/PKB substrate 40 kDa)
% 11. PRAS40  at pT246	 (proline-rich AKT/PKB substrate 40 kDa)


% Shift the two data sets separately
% Lag between responses and covariates is set equal to 1

data_mTOR_1_res = data_mTOR_1(:,2:end);     % Remove first observation 
data_mTOR_1_cov = data_mTOR_1(:,1:(end-1)); % Remove last observation 

data_mTOR_2_res = data_mTOR_2(:,2:end);     % Remove first observation 
data_mTOR_2_cov = data_mTOR_2(:,1:(end-1)); % Remove last observation 

% Then merge the covariate data:

% COVARIATE DATA (11-by-18)
data_mTOR_cov = [data_mTOR_1_cov,data_mTOR_2_cov];

% and merge the response data:

% RESPONSE DATA (11-by-18)
data_mTOR_res = [data_mTOR_1_res,data_mTOR_2_res];

% SUMMARY 
% After preprocessing, we have:
% S=11 responses    (phosphorylation sites)
% N=11 covariates   (phospyrylation sites with time lag 1)
% T=18 data points  (we lost one data point per data set)

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Number of RJMCMC iterations
% We have used 
% n_iterations = 100000;

% To reduce computational time, let's here reduce to:
n_iterations = 1000; % (much too short!!!)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Hyperparameters for Wishart prior on W  = SIGMA^{-1}
[S,~] = size(data_mTOR_res); % S = no. of responses
alpha = 1*(S+2);             % defaut degrees of freedom (wishart prior)
V_Mat = (alpha-S-1)*eye(S);  % default scale matrix (Wishart prior)


% PERFORM MONTE CARLO APPROXIMATION TO SPECIFY THE PARAMETER 'lambda'
n_rep = 10000;
[lambda] = MONTE_CARLO_lambda(V_Mat, alpha, n_rep);

% Prior of the covariate-response interaction regression coefficients
% are N(0,lambda) distributions

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Run a RJMCMC simulation with the M_{1,1} model
[scores_11_1, scores_11_2] = M_SCORES_11(V_Mat, alpha, lambda, data_mTOR_res, data_mTOR_cov, n_iterations);


% OUTPUT

% scores_11_1(i,j) is the interaction score for e_i -> e_j 
% Here y_{i,m_t} -> y_{j,m_t}
% 
% scores_11_1(i,j) is the interaction score for z_i -> y_j
% Here y_{i,m_t} -> y_{j,m_{t+1}}

% The error-error interaction scores
scores_11_1

% The covariate-response interaction scores
scores_11_2


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% RJMCMC INFERENCE FOR THE OTHER THREE MODEL VARIANTS

% Run a RJMCMC simulation with the M_{0,0} model
[scores_00_1, scores_00_2] = M_SCORES_00(V_Mat, alpha, lambda, data_mTOR_res, data_mTOR_cov, n_iterations);
scores_00_1
scores_00_2

% Run a RJMCMC simulation with the M_{1,0} model
[scores_10_1, scores_10_2] = M_SCORES_10(V_Mat, alpha, lambda, data_mTOR_res, data_mTOR_cov, n_iterations);
scores_10_1
scores_10_2

% Run a RJMCMC simulation with the M_{0,1} model
[scores_01_1, scores_01_2] = M_SCORES_01(V_Mat, alpha, lambda, data_mTOR_res, data_mTOR_cov, n_iterations);
scores_01_1
scores_01_2
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% RJMCMC FOR STATIC BAYESIAN NETWORK
[scores_S_1, scores_S_2] = M_SCORES_S(V_Mat, alpha, lambda, data_mTOR_res, data_mTOR_cov, n_iterations);
scores_S_1
scores_S_2

% RJMCMC FOR DYNAMIC BAYESIAN NETWORK
[scores_D_1, scores_D_2] = M_SCORES_D(V_Mat, alpha, lambda, data_mTOR_res, data_mTOR_cov, n_iterations);
scores_D_1
scores_D_2

return
