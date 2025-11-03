function [data_on,data_off] = PREPARE_THE_YEAST_DATA(data_on_original,data_off_original)

% remove washing periods
data_on  = data_on_original(:,2:end);
data_off = data_off_original(:,2:end);

[n,m_1] = size(data_on);
[~,m_2] = size(data_off);

% Merge the remaining data (without washing period points)
data = [data_on,data_off];

% Combine all 5 genes in one vector
VEC = [];
for i=1:5
    VEC = [VEC,data(i,:)];
end

% Make a global z-score transformation
data = (data-mean(VEC))/std(VEC);

% Again subdivide the data into on and off 
data_on  = data(:,1:m_1);
data_off = data(:,(m_1+1):(m_1+m_2));

end
