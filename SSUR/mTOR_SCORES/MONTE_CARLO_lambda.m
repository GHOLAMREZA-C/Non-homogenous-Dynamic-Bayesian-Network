function [lambda] = MONTE_CARLO_lambda(V_Mat, alpha, n_rep)

[S,~] = size(V_Mat);
SCALE_MAT = inv(V_Mat);

DAG = zeros(S,S);

% GENERATE FULL DAG
for i=1:S
    for j=1:S
        if (i<j)
        DAG(i,j) = 1;
        end
    end
end

indices = find(DAG);

[order_DAG] = topological_sort(DAG);

OUT = [];

for j=1:n_rep
    
    W         = wishrnd(SCALE_MAT,alpha); % E[W] = alpha * SCALE_MAT 
                                          % E[SIGMA] = 1/(alpha-S-1) * inv(SCALE_MAT)
                                          % E[SIGMA] = 1/(alpha-S-1) * V_Mat
                                          % E[SIGMA] = eye(S)
    SIGMA     = inv(W);
    
    % To be filled:
    V_VEC = zeros(S,1);
    B_MAT = zeros(S,S);

    for i=1:S
   
        parents_i = find(DAG(:,i));
    
        if (~isempty(parents_i))
        
            SIGMA_parents     = SIGMA(parents_i,parents_i);
            R                 = chol(SIGMA_parents); 
            R_inv             = R\eye(length(parents_i));   
            SIGMA_parents_inv = R_inv * R_inv';
        
            B_MAT(parents_i,i) =             (SIGMA(i,parents_i) * SIGMA_parents_inv)';
            V_VEC(i,1)         = SIGMA(i,i) - SIGMA(i,parents_i) * SIGMA_parents_inv * SIGMA(parents_i,i);
        else
            V_VEC(i,1) = SIGMA(i,i);
        end
    
    end

    B_MAT = B_MAT(order_DAG,order_DAG);
    
    values = B_MAT(indices);
    ind    = randperm(S);

    OUT = [OUT;values(ind)];

end

lambda = var(OUT);

return

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

function order = topological_sort(dag) 

n          = length(dag);
indeg      = zeros(1,n);
zero_indeg = [];          % a stack of nodes with no parents

for i=1:n
indeg(i) = length(find(dag(:,i)));
  
     if indeg(i)==0
     zero_indeg = [i zero_indeg];
     end
  
end

t=1;
order = zeros(1,n);

while ~isempty(zero_indeg)
  v = zero_indeg(1); % pop v
  zero_indeg = zero_indeg(2:end);
  order(t) = v;
  t = t + 1;
  cs = find(dag(v,:));
  
  for j=1:length(cs)
    c = cs(j);
    indeg(c) = indeg(c) - 1;
      if indeg(c) == 0
      zero_indeg = [c zero_indeg]; % push c n_nodes = n;
      end
  end
  
end

return
