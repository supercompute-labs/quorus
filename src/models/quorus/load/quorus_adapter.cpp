#include "basalt/models/quorus/load/quorus_adapter.hpp"
#include "basalt/core/json.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::models::quorus {

bool QuorusAdapter::load(const core::ModelFile& file, int override_passes, std::string& err) {
    free();

    const auto* sec = file.find_section("quorus");
    if (!sec || sec->size == 0) {
        cfg.enabled = false;
        return true;
    }

    std::string meta_bytes;
    if (!file.read_section("meta", meta_bytes, err)) return false;
    core::Json meta;
    if (!core::parse_json(meta_bytes, meta, err)) return false;

    if (const auto* qm = meta.find("quorus"); qm && qm->is_object()) {
        if (const auto* v = qm->find("enabled")) cfg.enabled = v->as_bool(true);
        if (const auto* v = qm->find("loop_start")) cfg.loop_start = (int) v->as_int(16);
        if (const auto* v = qm->find("loop_end")) cfg.loop_end = (int) v->as_int(32);
        if (const auto* v = qm->find("max_passes")) cfg.max_passes = (int) v->as_int(3);
        if (const auto* v = qm->find("lora_rank")) cfg.lora_rank = (int) v->as_int(16);
        if (const auto* v = qm->find("lora_alpha")) cfg.lora_alpha = (float) v->as_double(32.0);
    } else {
        cfg.enabled = true;
    }
    cfg.num_passes = override_passes > 0 ? std::min(override_passes, cfg.max_passes) : std::min(2, cfg.max_passes);

    // Read the entire `quorus` section (~160-240 MB) once and upload to GPU 0.
    std::string raw;
    if (!file.read_section("quorus", raw, err)) return false;
    arena_bytes = raw.size();
    if (const cudaError_t ce = cudaMalloc(&d_arena, arena_bytes); ce != cudaSuccess) {
        err = std::string("quorus: cudaMalloc(") + std::to_string(arena_bytes) + ") failed: " + cudaGetErrorString(ce);
        return false;
    }
    if (const cudaError_t ce = cudaMemcpy(d_arena, raw.data(), arena_bytes, cudaMemcpyHostToDevice); ce != cudaSuccess) {
        err = std::string("quorus: cudaMemcpy H2D failed: ") + cudaGetErrorString(ce);
        free();
        return false;
    }

    const auto* tensors = meta.find("tensors");
    if (!tensors || !tensors->is_object()) {
        err = "quorus: meta missing 'tensors' object";
        free();
        return false;
    }

    const uint8_t* d_base = static_cast<const uint8_t*>(d_arena);
    const uint8_t* h_base = reinterpret_cast<const uint8_t*>(raw.data());

    for (const auto& [name, info] : tensors->as_object()) {
        if (name.rfind("quorus.", 0) != 0) continue;
        const auto* sec_name = info.find("section");
        if (!sec_name || sec_name->as_string("") != "quorus") continue;
        const uint64_t off = (uint64_t) info.find("offset")->as_int(0);
        const uint64_t bytes = (uint64_t) info.find("bytes")->as_int(0);
        if (off + bytes > arena_bytes) {
            err = "quorus: tensor " + name + " out of bounds";
            free();
            return false;
        }
        const void* d_ptr = d_base + off;
        const void* h_ptr = h_base + off;

        if (name == "quorus.mixer.branch_mix") workspace.branch_mix = static_cast<const float*>(d_ptr);
        else if (name == "quorus.mixer.norm.weight") workspace.mixer_norm = static_cast<const __nv_bfloat16*>(d_ptr);
        else if (name == "quorus.mixer.anchor_gate.weight") workspace.anchor_gate_w = static_cast<const __nv_bfloat16*>(d_ptr);
        else if (name == "quorus.mixer.anchor_gate.bias") workspace.anchor_gate_b = static_cast<const float*>(d_ptr);
        else if (name == "quorus.entry.pass_emb.weight") workspace.pass_emb = static_cast<const __nv_bfloat16*>(d_ptr);
        else if (name == "quorus.entry.norm.weight") workspace.entry_norm = static_cast<const __nv_bfloat16*>(d_ptr);
        else if (name == "quorus.entry.read_gate.weight") workspace.read_gate_w = static_cast<const __nv_bfloat16*>(d_ptr);
        else if (name == "quorus.entry.write_gate") workspace.write_gate = static_cast<const float*>(d_ptr);
        else if (name.rfind("quorus.blk.", 0) == 0) {
            // Format: quorus.blk.<layer>.<proj>.(lora_A|lora_B|pass_gates)
            const std::string rest = name.substr(sizeof("quorus.") - 1);
            const size_t dot = rest.rfind('.');
            if (dot == std::string::npos) continue;
            const std::string key = rest.substr(0, dot);
            const std::string leaf = rest.substr(dot + 1);
            auto& entry = loras[key];
            if (leaf == "lora_A") {
                entry.lora_A = static_cast<const __nv_bfloat16*>(d_ptr);
                if (const auto* sh = info.find("shape"); sh && sh->is_array() && sh->as_array().size() == 2) {
                    entry.K = (int) sh->as_array()[1].as_int(0);
                }
            } else if (leaf == "lora_B") {
                entry.lora_B = static_cast<const __nv_bfloat16*>(d_ptr);
                if (const auto* sh = info.find("shape"); sh && sh->is_array() && sh->as_array().size() == 2) {
                    entry.N = (int) sh->as_array()[0].as_int(0);
                }
            } else if (leaf == "pass_gates") {
                const size_t n = bytes / sizeof(float);
                host_gates.emplace_back(n);
                std::memcpy(host_gates.back().data(), h_ptr, n * sizeof(float));
                entry.pass_gates_host = host_gates.back().data();
            }
        }
    }

    basalt::log::info("basalt quorus",
                      "loaded adapter: %.1f MiB on GPU 0, layers %d..%d, passes=%d/%d, %zu LoRA hooks",
                      (double) arena_bytes / (1024.0 * 1024.0),
                      cfg.loop_start, cfg.loop_end, cfg.num_passes, cfg.max_passes, loras.size());
    return true;
}

}  // namespace basalt::models::quorus
