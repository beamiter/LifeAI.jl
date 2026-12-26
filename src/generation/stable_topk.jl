# Rank finite host scores in descending order with stable index ties.
# Callers supply one-based vectors and 1 <= k <= length(scores).
function _stable_topk_workspace(scores, k)
    return Vector{Int}(undef, k <= 16 ? k : min(2k, length(scores)))
end

function _stable_topk_order!(order, scores, k)
    if k <= 16
        # Insertion in index order preserves ties without index comparisons.
        @inbounds for i in eachindex(scores)
            i > k && !isless(scores[order[k]], scores[i]) && continue
            pos = min(i, k)
            while pos > 1 && isless(scores[order[pos - 1]], scores[i])
                order[pos] = order[pos - 1]
                pos -= 1
            end
            order[pos] = i
        end
        return view(order, 1:k)
    end

    # Keep k candidates and at most k challengers in the same buffer.
    # Break ties by index since PartialQuickSort is unstable.
    key(i) = (-scores[i], i)
    @inbounds for i in 1:k
        order[i] = i
    end
    worst = minimum(view(scores, 1:k))
    count = k
    @inbounds for i in (k + 1):length(scores)
        # Later entries never displace an equal score.
        isless(worst, scores[i]) || continue
        count += 1
        order[count] = i
        if count == length(order) && i < length(scores)
            # Select only the cutoff. PartialQuickSort(k) specifies the
            # kth entry, so retain its peers explicitly in the same buffer.
            sort!(order; alg=PartialQuickSort(k), by=key)
            cutoff = key(order[k])
            worst = scores[order[k]]
            count = 0
            for index in order
                isless(cutoff, key(index)) && continue
                count += 1
                order[count] = index
            end
        end
    end
    sort!(view(order, 1:count); alg=PartialQuickSort(1:k), by=key)
    return view(order, 1:k)
end

_stable_topk_order(scores, k) =
    _stable_topk_order!(_stable_topk_workspace(scores, k), scores, k)
