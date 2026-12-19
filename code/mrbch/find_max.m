function [maxPosition1,maxRow,maxCol,maxTime] = find_max(cellArray)
%FIND_MAX Find the maximum value across a cell array of matrices.
maxValue = -10000000000;
maxPosition = [];
maxPosition1 = 1;
for i = 1:length(cellArray)
    currentMatrix = cellArray{i};
    [maxValueInMatrix, maxPositionInMatrix] = max(currentMatrix(:));
    if maxValueInMatrix > maxValue
        maxValue = maxValueInMatrix;
        maxPosition = maxPositionInMatrix;
        maxPosition1 = i;
    end
end
[maxRow, maxCol, maxTime] = ind2sub(size(cellArray{maxPosition1}), maxPosition);
end

