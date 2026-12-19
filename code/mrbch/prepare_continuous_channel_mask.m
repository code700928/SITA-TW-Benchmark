function [channel, candidate_cell] = prepare_continuous_channel_mask( ...
    radar_tbegin_cell, radar_tend_cell, candidate_cell, radar_constraint, radar_window, candidate_demand_cell)
%PREPARE_CONTINUOUS_CHANNEL_MASK Precompute exact [begin,end) channel masks.
% The compact per-radar arrays are reused throughout one constructive run.

radar_num = numel(candidate_cell);
if nargin < 5 || isempty(radar_window)
    radar_window = [-inf(radar_num, 1), inf(radar_num, 1)];
end
if nargin < 6 || isempty(candidate_demand_cell)
    candidate_demand_cell = cellfun(@(x) ones(size(x)), candidate_cell, ...
        'UniformOutput', false);
end

capacity = round(double(radar_constraint(:)));
channel.remaining = cell(radar_num, 1);
channel.linear_index = cell(radar_num, 1);
channel.segment_start = cell(radar_num, 1);
channel.segment_stop = cell(radar_num, 1);
channel.lookup = cell(radar_num, 1);
channel.segment_count = zeros(radar_num, 1);
channel.demand = cell(radar_num, 1);

for r = 1:radar_num
    begin_all = double(radar_tbegin_cell{r}(:));
    end_all = double(radar_tend_cell{r}(:));
    values = candidate_cell{r}(:);
    demand_all = round(double(candidate_demand_cell{r}(:)));
    valid = values ~= 0 & isfinite(begin_all) & isfinite(end_all) & ...
        end_all > begin_all & begin_all >= radar_window(r, 1) & ...
        end_all <= radar_window(r, 2) & demand_all >= 1 & ...
        demand_all <= capacity(r) & capacity(r) > 0;
    candidate_cell{r}(~reshape(valid, size(candidate_cell{r}))) = 0;
    ids = find(valid);
    channel.linear_index{r} = ids;
    channel.demand{r} = demand_all(ids);
    lookup = zeros(numel(values), 1, 'uint32');

    if isempty(ids)
        channel.remaining{r} = zeros(0, 1);
        channel.segment_start{r} = zeros(0, 1, 'uint32');
        channel.segment_stop{r} = zeros(0, 1, 'uint32');
        channel.lookup{r} = lookup;
        continue;
    end

    endpoints = unique([begin_all(ids); end_all(ids)]);
    [~, first] = ismember(begin_all(ids), endpoints);
    [~, stop] = ismember(end_all(ids), endpoints);
    lookup(ids) = uint32(1:numel(ids));
    channel.lookup{r} = lookup;
    channel.segment_start{r} = uint32(first);
    channel.segment_stop{r} = uint32(stop);
    channel.segment_count(r) = numel(endpoints) - 1;
    channel.remaining{r} = repmat(capacity(r), channel.segment_count(r), 1);
end
end
