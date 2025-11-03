
function SCRIPT_TOY()

S = 38;   % no. of responses
N = 38;   % no. of covariates
T = 500;  % no. of data points

% Assume that the covariate values are independent N(0,1) distributed
toy_data_cov = randn(N,T); 

% Initialise all errors with zeros
toy_data_error = zeros(S,T);

% E1, E2, E3 and E4 are just N(0,1) random numbers
toy_data_error(1:4,:) = randn(4,T); 

% For error E5 assume: E3->E5<-E4
toy_data_error(5,:) =  toy_data_error(3,:) + toy_data_error(4,:) + 0.1 * randn(1,T);

% Initialise S-by-T response value matrix with zeros
toy_data_res = zeros(S,T);

% Fill in errors and add some covariate-response interactions
% Z1 -> Y1 <- Z2
% Z3 -> Y2

toy_data_res(1,:) = toy_data_error(1,:) + 1*toy_data_cov(1,:) - 0.5*toy_data_cov(2,:);
toy_data_res(2,:) = toy_data_error(2,:) + 1*toy_data_cov(3,:);
toy_data_res(3,:) = toy_data_error(3,:);
toy_data_res(4,:) = toy_data_error(4,:);
toy_data_res(5,:) = toy_data_error(5,:);


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Number of RJMCMC iterations
% We have used n_iterations = 100000;

% To reduce computational time
n_iterations = 20000; 
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Hyperparameters for Wishart prior on W  = SIGMA^{-1}
[S,~] = size(toy_data_res);  % S = no. of responses
alpha = 1*(S+2);             % defaut degrees of freedom (wishart prior)
V_Mat = (alpha-S-1)*eye(S);  % default scale matrix (Wishart prior)


% PERFORM MONTE CARLO APPROXIMATION TO SPECIFY THE PARAMETER 'lambda'
n_rep = 10000;
[lambda] = MONTE_CARLO_lambda(V_Mat, alpha, n_rep);

% Prior of the covariate-response interaction regression coefficients
% are N(0,lambda) distributions

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Run a RJMCMC simulation with the M_{1,1} model
[scores_11_1, scores_11_2] = M_SCORES_11(V_Mat, alpha, lambda, toy_data_res, toy_data_cov, n_iterations);


% scores_11_1(i,j) is the interaction score for E_i -> E_j 
scores_11_1

% scores_11_1(i,j) is the interaction score for Z_i -> Y_j
scores_11_2


% The 5 true interactions have scores
scores_11_1(3,5) % E3 -> E5
scores_11_1(4,5) % E4 -> E5

scores_11_2(1,1) % Z1 -> Y1
scores_11_2(2,1) % Z2 -> Y1
scores_11_2(3,2) % Z3 -> Y2





return
