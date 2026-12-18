    const uint lane = thread_position_in_threadgroup.x;
    apxinf_router_topk<T, NE>::template write<K>(logits, lane, indices, scores);
