function [fitness, stats] = ECHSATT_dynamic_continuous( ...
    radar_num, radar_tbegin_cell, radar_tend_cell, radar_pr_cell, ...
    weapon_pr_matrix, danyao_constraint, strike_constraint, radar_constraint, ...
    weapon_vp_matrix, col, V_matrix, ~, varargin) %#ok<INUSD>
%ECHSATT_DYNAMIC_CONTINUOUS ECHSATT with exact continuous-time channel load.
% Each radar stores a piecewise-constant remaining-capacity function. A task
% occupies the half-open interval [begin,end).

t_total = tic;
radar_vpq_cell = radar_pr_cell;
radar_pq_cell = radar_pr_cell;
radar_capacity = double(radar_constraint(:)');
target_channel_demand = ones(1, col);
if ~isempty(varargin) && isnumeric(varargin{1}) && numel(varargin{1}) == col
    target_channel_demand = round(double(varargin{1}(:)'));
end
weapon_num = size(weapon_pr_matrix, 1);
time_num = size(weapon_pr_matrix, 3);
weapon_launch_gap = zeros(1, weapon_num);
if numel(varargin) >= 2 && isnumeric(varargin{2}) && numel(varargin{2}) == weapon_num
    weapon_launch_gap = round(double(varargin{2}(:)'));
end
assert(all(weapon_launch_gap >= 0), 'Weapon launch gaps must be nonnegative.');
launch_slots = time_num + max([0, weapon_launch_gap - 1]);
launch_used = false(weapon_num, launch_slots);
candidate_demand_cell = cell(1, radar_num);

for r = 1:radar_num
    radar_vpq_cell{r} = radar_vpq_cell{r} .* weapon_vp_matrix;
    radar_pq_cell{r} = radar_pq_cell{r} .* weapon_pr_matrix;
    candidate_demand_cell{r} = repmat(reshape(target_channel_demand, 1, col, 1), ...
        size(radar_vpq_cell{r}, 1), 1, size(radar_vpq_cell{r}, 3));
end

[channel, radar_vpq_cell] = prepare_continuous_channel_mask( ...
    radar_tbegin_cell, radar_tend_cell, radar_vpq_cell, radar_capacity, [], ...
    candidate_demand_cell);

pr_survive = ones(1, col);
attempts = 0;
accepted = 0;
rejected_channel = 0;
rejected_resource = 0;
rejected_transfer = 0;
channel_time = 0;
max_segments = ones(1, radar_num);
eager_channel_pruned = 0;
newly_saturated_segments = 0;
eager_transfer_pruned = 0;
selected_radar = zeros(0, 1);
selected_weapon = zeros(0, 1);
selected_target = zeros(0, 1);
selected_launch = zeros(0, 1);
selected_probability = zeros(0, 1);

while sum_cell(radar_vpq_cell) ~= 0
    [r, w, target, launch] = find_max(radar_vpq_cell);
    attempts = attempts + 1;

    if danyao_constraint(w) <= 0 || strike_constraint(target) <= 0
        radar_vpq_cell{r}(w, target, launch) = 0;
        rejected_resource = rejected_resource + 1;
        continue;
    end

    gap = weapon_launch_gap(w);
    if gap > 0 && any(launch_used(w, launch:(launch + gap - 1)))
        radar_vpq_cell{r}(w, target, launch) = 0;
        rejected_transfer = rejected_transfer + 1;
        continue;
    end

    begin_time = double(radar_tbegin_cell{r}(w, target, launch));
    end_time = double(radar_tend_cell{r}(w, target, launch));
    if radar_capacity(r) <= 0 || ~isfinite(begin_time) || ...
            ~isfinite(end_time) || end_time <= begin_time
        radar_vpq_cell{r}(w, target, launch) = 0;
        rejected_channel = rejected_channel + 1;
        continue;
    end

    linear_index = sub2ind(size(radar_vpq_cell{r}), w, target, launch);
    t_channel = tic;
    [ok, channel, radar_vpq_cell, pruned, saturated] = ...
        reserve_and_prune_continuous_channel_mask( ...
        channel, radar_vpq_cell, r, linear_index);
    channel_time = channel_time + toc(t_channel);
    if ~ok
        radar_vpq_cell{r}(w, target, launch) = 0;
        rejected_channel = rejected_channel + 1;
        continue;
    end

    eager_channel_pruned = eager_channel_pruned + pruned;
    newly_saturated_segments = newly_saturated_segments + saturated;
    max_segments(r) = max(max_segments(r), channel.segment_count(r));
    accepted = accepted + 1;
    danyao_constraint(w) = danyao_constraint(w) - 1;
    strike_constraint(target) = strike_constraint(target) - 1;
    selected_failure = 1 - radar_pq_cell{r}(w, target, launch);
    pr_survive(target) = pr_survive(target) * selected_failure;
    selected_radar(end+1, 1) = r; %#ok<AGROW>
    selected_weapon(end+1, 1) = w; %#ok<AGROW>
    selected_target(end+1, 1) = target; %#ok<AGROW>
    selected_launch(end+1, 1) = launch; %#ok<AGROW>
    selected_probability(end+1, 1) = radar_pq_cell{r}(w, target, launch); %#ok<AGROW>

    if gap > 0
        launch_used(w, launch:(launch + gap - 1)) = true;
        first_conflict_launch = max(1, launch - gap + 1);
        last_conflict_launch = min(time_num, launch + gap - 1);
        for rr = 1:radar_num
            conflict_slice = radar_vpq_cell{rr}(w, :, ...
                first_conflict_launch:last_conflict_launch);
            eager_transfer_pruned = eager_transfer_pruned + nnz(conflict_slice);
            radar_vpq_cell{rr}(w, :, first_conflict_launch:last_conflict_launch) = 0;
        end
    end

    for rr = 1:radar_num
        radar_vpq_cell{rr}(w, target, launch) = 0;
        radar_vpq_cell{rr}(:, target, :) = ...
            radar_vpq_cell{rr}(:, target, :) * selected_failure;
    end

    if danyao_constraint(w) <= 0
        for rr = 1:radar_num
            radar_vpq_cell{rr}(w, :, :) = 0;
        end
    end
    if strike_constraint(target) <= 0
        for rr = 1:radar_num
            radar_vpq_cell{rr}(:, target, :) = 0;
        end
    end
end

fitness = sum((1 - pr_survive) .* V_matrix);
min_remaining = inf;
for r = 1:radar_num
    if ~isempty(channel.remaining{r})
        min_remaining = min(min_remaining, min(channel.remaining{r}));
    end
end
if isinf(min_remaining)
    min_remaining = 0;
end
stats = struct('attempts', attempts, 'accepted', accepted, ...
    'rejected_channel', rejected_channel, ...
    'rejected_resource', rejected_resource, ...
    'rejected_transfer', rejected_transfer, ...
    'channel_time', channel_time, 'total_time', toc(t_total), ...
    'eager_channel_pruned', eager_channel_pruned, ...
    'eager_transfer_pruned', eager_transfer_pruned, ...
    'newly_saturated_segments', newly_saturated_segments, ...
    'max_segments_by_radar', max_segments, ...
    'max_segments', max(max_segments), ...
    'min_remaining_capacity', min_remaining, ...
    'capacity_feasible', min_remaining >= 0, ...
    'selected_radar', selected_radar, ...
    'selected_weapon', selected_weapon, ...
    'selected_target', selected_target, ...
    'selected_launch', selected_launch, ...
    'selected_probability', selected_probability);
end
