function [sum1] = sum_cell(cellArray)
%SUM_CELL Sum all elements across a cell array of matrices.
totalSum = zeros(size(cellArray{1}));
% Accumulate across cells.
for i = 1:length(cellArray)
    % Current matrix.
    currentMatrix = cellArray{i};   
    % Add to total.
    totalSum = totalSum + currentMatrix;
end
sum1=sum(totalSum(:));

end

