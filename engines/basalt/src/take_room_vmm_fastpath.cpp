// Extracted fix: Elastic VMM Free-VRAM Fast Path Before Evicting GPU Expert Copies (Phase 4)
// Source path: basalt-repo/src/models/inkling2/model.cpp (against jesdga95/basalt v0.6.2 68f775b3)
// Hardware scope: Universal pattern for ANY GPU engine using elastic VMM expert loans beside
//                 an on-demand KV pool (16-96 GB GPUs, Windows & Linux).
// Effect: Upstream v0.6.2 unconditionally demoted 1,136 MiB (266 GPU experts) during wide prompt
//         chunks even when 14.2 GiB VRAM was free! Checking free room above the elastic floor first
//         lifted Inkling Cyber v2 1M (#46) prefill +51.0% solo (14,346 -> 21,659 tok/s) and +43.4%
//         dual-slot (15,105 -> 21,382 tok/s) with 0 expert evictions.

Take InklingModel::take_room(uint64_t bytes) {
    wide_out_.clear();
    if (!copies() || lent_ || wedged() || loaned() > 0) return Take::Refused;
    const uint64_t keep  = held_free(elastic_keep()) + late_room();
    const uint64_t room0 = room();

    // Fast path: if free VRAM already covers the elastic floor plus the wider prompt chunk,
    // reserve from free room directly without evicting and re-uploading GPU expert copies.
    if (room0 >= keep + bytes) {
        room_ -= (int64_t) bytes;
        return Take::Taken;
    }

    // Only demote the exact shortfall when free VRAM is actually tight:
    const uint64_t need = keep + bytes - room0;
    const uint64_t paid = (uint64_t) copy_maps_.size() * copy_lay_.gran;
    if (paid < need) return Take::Refused;

    const std::vector<size_t> held = by_score_desc(heat_, copy_slots_);
    std::vector<uint8_t> kept(copy_.size(), 0);
    wide_out_.reserve(held.size());
    uint64_t freed = 0;
    if (!demote(need, freed)) return Take::Failed;
    left_out(held, copy_slots_, kept, wide_out_);
    if (room() < keep + bytes)
        return give_room(0) ? Take::Refused : Take::Failed;
    room_ -= (int64_t) bytes;
    return Take::Taken;
}
