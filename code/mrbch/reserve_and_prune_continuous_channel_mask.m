function [ok, channel, candidate_cell, pruned_count, saturated_count] = ...
    reserve_and_prune_continuous_channel_mask(channel, candidate_cell, radar, linear_index)
%RESERVE_AND_PRUNE_CONTINUOUS_CHANNEL_MASK Reserve once and eagerly mask conflicts.
% No candidate loop is used: a zero-capacity prefix sum tests every active
% candidate of the selected radar in one vectorized operation.

pruned_count = 0;
saturated_count = 0;
local = double(channel.lookup{radar}(linear_index));
if local == 0
    ok = false;
    return;
end

first = double(channel.segment_start{radar}(local));
stop = double(channel.segment_stop{radar}(local));
span = first:(stop - 1);
remaining = channel.remaining{radar};
demand = channel.demand{radar}(local);
if isempty(span) || any(remaining(span) < demand)
    candidate_cell{radar}(linear_index) = 0;
    ok = false;
    return;
end

before = remaining(span);
remaining(span) = before - demand;
channel.remaining{radar} = remaining;
saturated_count = nnz(before > 0 & remaining(span) == 0);
candidate_cell{radar}(linear_index) = 0;

ids = channel.linear_index{radar};
active = candidate_cell{radar}(ids) ~= 0;
active_local = find(active);
if ~isempty(active_local)
    active_demand = channel.demand{radar}(active_local);
    blocked = false(numel(active_local), 1);
    for required = unique(active_demand(:))'
        local_mask = active_demand == required;
        insufficient_prefix = [0; cumsum(remaining < required)];
        blocked(local_mask) = ...
            insufficient_prefix(double(channel.segment_stop{radar}(active_local(local_mask)))) - ...
            insufficient_prefix(double(channel.segment_start{radar}(active_local(local_mask)))) > 0;
    end
    blocked_ids = ids(active_local(blocked));
    pruned_count = numel(blocked_ids);
    candidate_cell{radar}(blocked_ids) = 0;
end
ok = true;
end
