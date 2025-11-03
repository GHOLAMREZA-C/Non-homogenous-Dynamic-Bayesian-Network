

function SCRIPT_MAKE_PLOTS()

load('OUT_00','OUT_00')
load('OUT_11','OUT_11')
load('OUT_01','OUT_01')
load('OUT_10','OUT_10')
load('OUT_D','OUT_D')
load('OUT_S','OUT_S')


% For each model approximate the 18 predictive probabilities
x_00 = [];
x_01 = [];
x_10 = [];
x_11 = [];
x_S  = [];
x_D  = [];

% Compute and collect the model-specific log predictive probabilities
for i=1:18
    x_00 = [x_00,log(mean(exp(OUT_00(i,1:end)-max(OUT_00(i,:))))) + max(OUT_00(i,:))]; 
    x_01 = [x_01,log(mean(exp(OUT_01(i,1:end)-max(OUT_01(i,:))))) + max(OUT_01(i,:))];   
    x_10 = [x_10,log(mean(exp(OUT_10(i,1:end)-max(OUT_10(i,:))))) + max(OUT_10(i,:))]; 
    x_11 = [x_11,log(mean(exp(OUT_11(i,1:end)-max(OUT_11(i,:))))) + max(OUT_11(i,:))];  
    x_S  = [x_S, log(mean(exp(OUT_S(i,1:end)-max(OUT_S(i,:))))) + max(OUT_S(i,:))]; 
    x_D  = [x_D, log(mean(exp(OUT_D(i,1:end)-max(OUT_D(i,:))))) + max(OUT_D(i,:))];     
end


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Make figure to compare M_S, M_D, M_{0,0} and M_{1,1}

figure(1)
clf
subplot(1,2,1)
boxplot([x_D;x_S;x_00;x_11]','Symbol','black+')
a = get(get(gca,'children'),'children');   
set(a, 'Color', 'black');   
set(a,'linewidth',1)

subplot(1,2,2)
boxplot([x_11-x_D;x_11-x_S;x_11-x_00]','Symbol','black+') 
a = get(get(gca,'children'),'children');   
set(a, 'Color', 'black');   
set(a,'linewidth',1)
hold on
plot([0.5,3.5],[0,0],'-','Color',[0.9,0.9,0.9],'linewidth',2)
h = get(gca,'Children');
set(gca,'Children',[h(2) h(1)])


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Make figure to compare the four model variants M_{i,j} 


figure(2)
clf
subplot(1,2,1)
boxplot([x_00;x_10;x_01;x_11]','Symbol','black+')
a = get(get(gca,'children'),'children');   
set(a, 'Color', 'black');   
set(a,'linewidth',1)

subplot(1,2,2)
boxplot([x_11-x_00;x_11-x_10;x_11-x_01]','Symbol','black+') 
a = get(get(gca,'children'),'children');   
set(a, 'Color', 'black');   
set(a,'linewidth',1)
hold on
plot([0.5,3.5],[0,0],'-','Color',[0.9,0.9,0.9],'linewidth',2)
h = get(gca,'Children');
set(gca,'Children',[h(2) h(1)])

return

