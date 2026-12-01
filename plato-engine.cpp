#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "ggml-backend.h"
#include "llama.h"
#include "json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;

constexpr int kPromptLimit = 1536;
constexpr int kGenLimit = 768;
constexpr int kBatchSize = 256;

static void require(bool cond, const char *msg) {
    if (!cond) throw std::runtime_error(msg);
}

struct SteerSpec {
    int slot = -1;
    std::vector<float> vector;
    float alpha = 1.0f;
    bool preserve_norm = true;
    std::string scope = "last_and_decode"; // "last_only" | "last_and_decode" | "all_tokens"
};

struct SwapSpec {
    int slot = -1;
    int token_index = -1; // -1 means last prompt token, >= 0 means exact prompt token pos
    std::vector<float> vector;
    float blend = 1.0f;
    bool preserve_norm = false;
};

struct ProbeSpec {
    int slot = -1;
    std::vector<float> vector;
};

struct Hook {
    bool discover_only = false;
    std::vector<int> discovered_slots;
    int discovered_dim = 0;

    std::set<int> capture_slots;
    int capture_token_index = -1; // resolved to 0..prompt_n-1
    std::map<int, std::vector<float>> captured;

    std::optional<SwapSpec> swap;
    bool swap_applied = false;

    std::vector<SteerSpec> steers;
    int steer_edits = 0;

    std::optional<ProbeSpec> probe;
    std::vector<float> probe_scores;

    int start = 0;
    int n = 0;
    int prompt_n = 0;
    std::string error;

    bool decoding() const { return start >= prompt_n; }
    bool batch_contains(int pos) const { return pos >= start && pos < start + n; }
};

static bool parse_l_out_slot(const char *name_c, int &slot_out) {
    if (!name_c) return false;
    // Match exact "l_out-<digits>"
    if (std::strncmp(name_c, "l_out-", 6) != 0) return false;
    const char *p = name_c + 6;
    if (*p == '\0') return false;
    int val = 0;
    while (*p) {
        if (*p < '0' || *p > '9') return false;
        val = val * 10 + (*p - '0');
        ++p;
    }
    slot_out = val;
    return true;
}

static float vec_norm(const std::vector<float> &v) {
    double s = 0.0;
    for (float x : v) s += double(x) * double(x);
    return static_cast<float>(std::sqrt(s));
}

static void apply_residual_ops(Hook &h, int slot, ggml_tensor *tensor) {
    if (tensor->type != GGML_TYPE_F32 || tensor->ne[1] != h.n ||
        tensor->ne[2] != 1 || tensor->ne[3] != 1 || tensor->nb[0] != sizeof(float)) {
        return;
    }
    const size_t dim = static_cast<size_t>(tensor->ne[0]);

    if (h.discover_only) {
        h.discovered_dim = static_cast<int>(dim);
        if (std::find(h.discovered_slots.begin(), h.discovered_slots.end(), slot) == h.discovered_slots.end()) {
            h.discovered_slots.push_back(slot);
        }
        return;
    }

    // 1. Capture hidden state at target prompt token
    if (!h.decoding() && h.capture_slots.count(slot) && h.batch_contains(h.capture_token_index)) {
        const int local_i = h.capture_token_index - h.start;
        const size_t offset = static_cast<size_t>(local_i) * tensor->nb[1];
        std::vector<float> row(dim);
        ggml_backend_tensor_get(tensor, row.data(), offset, dim * sizeof(float));
        h.captured[slot] = std::move(row);
    }

    // 2. Direct Plato's Key hidden-state swap during prefill
    if (h.swap && h.swap->slot == slot && !h.decoding()) {
        const int target_pos = h.swap->token_index < 0 ? (h.prompt_n - 1) : h.swap->token_index;
        if (h.batch_contains(target_pos)) {
            require(h.swap->vector.size() == dim, "swap vector dimension mismatch");
            const int local_i = target_pos - h.start;
            const size_t offset = static_cast<size_t>(local_i) * tensor->nb[1];
            std::vector<float> row(dim);
            ggml_backend_tensor_get(tensor, row.data(), offset, dim * sizeof(float));
            const float orig_norm = vec_norm(row);
            const float b = h.swap->blend;
            for (size_t k = 0; k < dim; ++k) {
                row[k] = (1.0f - b) * row[k] + b * h.swap->vector[k];
            }
            if (h.swap->preserve_norm && orig_norm > 1e-6f) {
                const float nn = vec_norm(row);
                if (nn > 1e-6f) {
                    const float sc = orig_norm / nn;
                    for (size_t k = 0; k < dim; ++k) row[k] *= sc;
                }
            }
            ggml_backend_tensor_set(tensor, row.data(), offset, dim * sizeof(float));
            h.swap_applied = true;
        }
    }

    // 3. Additive multi-layer steering (Plato's Key rotated coding vectors)
    for (const auto &st : h.steers) {
        if (st.slot != slot) continue;
        require(st.vector.size() == dim, "steer vector dimension mismatch");
        bool active = false;
        int first_i = h.n - 1;
        int last_i = h.n - 1;

        if (st.scope == "all_tokens") {
            active = true;
            first_i = 0;
            last_i = h.n - 1;
        } else if (st.scope == "last_only") {
            if (!h.decoding() && h.batch_contains(h.prompt_n - 1)) {
                active = true;
                first_i = last_i = (h.prompt_n - 1) - h.start;
            }
        } else {
            // "last_and_decode"
            if (h.decoding()) {
                active = true;
                first_i = last_i = h.n - 1;
            } else if (h.batch_contains(h.prompt_n - 1)) {
                active = true;
                first_i = last_i = (h.prompt_n - 1) - h.start;
            }
        }

        if (active) {
            std::vector<float> row(dim);
            for (int local_i = first_i; local_i <= last_i; ++local_i) {
                const size_t offset = static_cast<size_t>(local_i) * tensor->nb[1];
                ggml_backend_tensor_get(tensor, row.data(), offset, dim * sizeof(float));
                const float orig_norm = vec_norm(row);
                for (size_t k = 0; k < dim; ++k) {
                    row[k] += st.alpha * st.vector[k];
                }
                if (st.preserve_norm && orig_norm > 1e-6f) {
                    const float nn = vec_norm(row);
                    if (nn > 1e-6f) {
                        const float sc = orig_norm / nn;
                        for (size_t k = 0; k < dim; ++k) row[k] *= sc;
                    }
                }
                ggml_backend_tensor_set(tensor, row.data(), offset, dim * sizeof(float));
                ++h.steer_edits;
            }
        }
    }

    // 4. Live rotated linear probe score (cosine similarity)
    if (h.probe && h.probe->slot == slot) {
        const bool is_last_prefill = !h.decoding() && h.batch_contains(h.prompt_n - 1);
        if (h.decoding() || is_last_prefill) {
            require(h.probe->vector.size() == dim, "probe vector dimension mismatch");
            const int local_i = h.decoding() ? (h.n - 1) : ((h.prompt_n - 1) - h.start);
            const size_t offset = static_cast<size_t>(local_i) * tensor->nb[1];
            std::vector<float> row(dim);
            ggml_backend_tensor_get(tensor, row.data(), offset, dim * sizeof(float));
            double dot = 0.0, nr = 0.0, np = 0.0;
            for (size_t k = 0; k < dim; ++k) {
                dot += double(row[k]) * double(h.probe->vector[k]);
                nr += double(row[k]) * double(row[k]);
                np += double(h.probe->vector[k]) * double(h.probe->vector[k]);
            }
            float cos_sim = (nr > 1e-12 && np > 1e-12) ? static_cast<float>(dot / (std::sqrt(nr) * std::sqrt(np))) : 0.0f;
            h.probe_scores.push_back(cos_sim);
        }
    }
}

static bool cb_eval(ggml_tensor *tensor, bool ask, void *opaque) {
    auto &h = *static_cast<Hook *>(opaque);
    if (!h.n || !h.error.empty()) return false;
    int slot = -1;
    if (!parse_l_out_slot(tensor->name, slot)) return false;

    bool wanted = h.discover_only ||
                  h.capture_slots.count(slot) > 0 ||
                  (h.swap && h.swap->slot == slot) ||
                  (h.probe && h.probe->slot == slot);
    if (!wanted) {
        for (const auto &st : h.steers) {
            if (st.slot == slot) { wanted = true; break; }
        }
    }
    if (!wanted) return false;
    if (ask) return true;

    try {
        apply_residual_ops(h, slot, tensor);
    } catch (const std::exception &e) {
        h.error = std::string(tensor->name) + ": " + e.what();
        return false;
    }
    return true;
}

static std::vector<llama_token> tokenize(const llama_vocab *v, const std::string &s, bool add_bos, bool parse_special = false) {
    std::vector<llama_token> out(s.size() + 16);
    int n = llama_tokenize(v, s.data(), static_cast<int>(s.size()), out.data(), static_cast<int>(out.size()), add_bos, parse_special);
    if (n < 0) {
        out.resize(-n + 4);
        n = llama_tokenize(v, s.data(), static_cast<int>(s.size()), out.data(), static_cast<int>(out.size()), add_bos, parse_special);
    }
    require(n >= 0, "tokenizer failed");
    out.resize(n);
    return out;
}

static std::string piece(const llama_vocab *v, llama_token id) {
    std::vector<char> out(128);
    int n = llama_token_to_piece(v, id, out.data(), static_cast<int>(out.size()), 0, true);
    if (n < 0) {
        out.resize(-n);
        n = llama_token_to_piece(v, id, out.data(), static_cast<int>(out.size()), 0, true);
    }
    if (n < 0) return "";
    return std::string(out.data(), n);
}

static void forward_batch(llama_context *ctx, Hook &h, const llama_token *ids, int n, int start) {
    h.n = n;
    h.start = start;
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(ctx), llama_batch_ext_free);
    require(bool(batch), "batch alloc failed");
    for (int i = 0; i < n; ++i) {
        const int idx = llama_batch_ext_add_token(batch.get(), 0, ids[i]);
        int pos = start + i;
        require(idx >= 0 && llama_batch_ext_set_pos(batch.get(), idx, &pos) &&
                llama_batch_ext_set_output_logits(batch.get(), idx, i == n - 1),
                "batch build failed");
    }
    const int status = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    llama_synchronize(ctx);
    if (!h.error.empty()) throw std::runtime_error(h.error);
    require(status == 0, "forward pass failed");
}

static json describe_top_logits(const float *logits, const llama_vocab *v, const json &watch, int top_k = 10) {
    const int n = llama_vocab_n_tokens(v);
    top_k = std::min(top_k, n);
    std::vector<int> ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    std::partial_sort(ids.begin(), ids.begin() + top_k, ids.end(), [&](int a, int b) {
        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    });
    const double max_l = logits[ids[0]];
    double z = 0.0;
    for (int i = 0; i < n; ++i) z += std::exp(double(logits[i]) - max_l);

    auto desc = [&](int id) -> json {
        return {
            {"id", id},
            {"text", piece(v, id)},
            {"logit", logits[id]},
            {"p", std::exp(double(logits[id]) - max_l) / z}
        };
    };

    json top = json::array();
    for (int i = 0; i < top_k; ++i) top.push_back(desc(ids[i]));

    json watched = json::object();
    if (watch.is_array()) {
        for (const auto &w : watch) {
            std::string txt = w.get<std::string>();
            auto toks = tokenize(v, txt, false, false);
            if (!toks.empty()) {
                watched[txt] = desc(toks[0]);
                watched[txt]["first_token_only"] = (toks.size() > 1);
            }
        }
    }
    return {{"top", std::move(top)}, {"watch", std::move(watched)}};
}

static json run_request(llama_context *ctx, const llama_vocab *v, Hook &h, const json &req, std::ofstream *bin_stream) {
    const std::string mode = req.value("mode", "run");
    if (mode == "inspect") {
        h = Hook{};
        h.discover_only = true;
        auto ids = tokenize(v, "Hello", true, false);
        h.prompt_n = static_cast<int>(ids.size());
        llama_memory_clear(llama_get_memory(ctx), true);
        forward_batch(ctx, h, ids.data(), h.prompt_n, 0);
        std::sort(h.discovered_slots.begin(), h.discovered_slots.end());
        return {
            {"id", req.value("id", json("inspect"))},
            {"n_embd", h.discovered_dim},
            {"slots", h.discovered_slots},
            {"n_slots", h.discovered_slots.size()}
        };
    }

    const std::string prompt = req.at("prompt").get<std::string>();
    const int max_tokens = req.value("max_tokens", 0);
    require(max_tokens >= 0 && max_tokens <= kGenLimit, "max_tokens out of range");
    const bool parse_special = req.value("parse_special", false);
    const bool add_bos = req.value("add_bos", true);
    auto prompt_ids = tokenize(v, prompt, add_bos, parse_special);
    const int n = static_cast<int>(prompt_ids.size());
    require(n > 0 && n <= kPromptLimit, "prompt token count out of range");

    h = Hook{};
    h.prompt_n = n;

    // Resolve target token index for capture (supports substring match OR explicit index)
    int cap_tok = req.value("token_index", -1);
    if (cap_tok < 0) cap_tok = n + cap_tok;
    cap_tok = std::clamp(cap_tok, 0, n - 1);
    h.capture_token_index = cap_tok;

    std::vector<int> cap_order;
    if (req.contains("capture_layers") && req["capture_layers"].is_array()) {
        for (const auto &sl : req["capture_layers"]) {
            int s = sl.get<int>();
            h.capture_slots.insert(s);
            cap_order.push_back(s);
        }
    }

    if (req.contains("swap") && req["swap"].is_object()) {
        const auto &sw = req["swap"];
        SwapSpec sp;
        sp.slot = sw.at("slot").get<int>();
        if (sw.contains("target_prefix") && sw["target_prefix"].is_string()) {
            auto ptoks = tokenize(v, sw["target_prefix"].get<std::string>(), add_bos, parse_special);
            sp.token_index = ptoks.empty() ? (n - 1) : static_cast<int>(ptoks.size()) - 1;
        } else {
            sp.token_index = sw.value("token_index", -1);
            if (sp.token_index < 0) sp.token_index = n + sp.token_index;
        }
        sp.token_index = std::clamp(sp.token_index, 0, n - 1);
        sp.vector = sw.at("vector").get<std::vector<float>>();
        sp.blend = sw.value("blend", 1.0f);
        sp.preserve_norm = sw.value("preserve_norm", false);
        h.swap = std::move(sp);
    }

    if (req.contains("steers") && req["steers"].is_array()) {
        for (const auto &stj : req["steers"]) {
            SteerSpec st;
            st.slot = stj.at("slot").get<int>();
            st.vector = stj.at("vector").get<std::vector<float>>();
            st.alpha = stj.value("alpha", 1.0f);
            st.preserve_norm = stj.value("preserve_norm", true);
            st.scope = stj.value("scope", "last_and_decode");
            h.steers.push_back(std::move(st));
        }
    }

    if (req.contains("probe") && req["probe"].is_object()) {
        ProbeSpec pr;
        pr.slot = req["probe"].at("slot").get<int>();
        pr.vector = req["probe"].at("vector").get<std::vector<float>>();
        h.probe = std::move(pr);
    }

    llama_memory_clear(llama_get_memory(ctx), true);
    for (int start = 0; start < n; start += kBatchSize) {
        forward_batch(ctx, h, prompt_ids.data() + start, std::min(kBatchSize, n - start), start);
    }

    json res = {
        {"id", req.value("id", json(nullptr))},
        {"prompt_tokens", n},
        {"capture_token_index", cap_tok},
        {"capture_token_text", piece(v, prompt_ids[cap_tok])}
    };

    if (req.value("return_logits", max_tokens > 0 || h.swap.has_value())) {
        const float *logits = llama_get_logits_ith(ctx, -1);
        require(logits != nullptr, "logits missing");
        auto info = describe_top_logits(logits, v, req.value("watch", json::array()), req.value("top_k", 8));
        res["top"] = std::move(info["top"]);
        res["watch"] = std::move(info["watch"]);
    }

    // Write captured vectors (either binary stream for max speed, or inline JSON)
    if (!cap_order.empty()) {
        if (bin_stream && bin_stream->is_open()) {
            size_t dim_written = 0;
            for (int sl : cap_order) {
                require(h.captured.count(sl) > 0, "missing captured slot");
                const auto &vec = h.captured.at(sl);
                dim_written = vec.size();
                bin_stream->write(reinterpret_cast<const char *>(vec.data()), vec.size() * sizeof(float));
            }
            res["captured_slots"] = cap_order;
            res["captured_dim"] = dim_written;
        } else {
            json vecs = json::object();
            for (int sl : cap_order) {
                if (h.captured.count(sl)) vecs[std::to_string(sl)] = h.captured.at(sl);
            }
            res["vectors"] = std::move(vecs);
        }
    }

    // Greedy generation (deterministic for clean A/B comparisons!)
    if (max_tokens > 0) {
        std::string text;
        std::string stop = "length";
        const int vocab_n = llama_vocab_n_tokens(v);
        std::vector<std::string> stop_seqs;
        if (req.contains("stop") && req["stop"].is_array()) {
            for (const auto &s : req["stop"]) stop_seqs.push_back(s.get<std::string>());
        }

        for (int step = 0; step < max_tokens; ++step) {
            const float *logits = llama_get_logits_ith(ctx, -1);
            require(logits != nullptr, "decode logits missing");
            const llama_token best = static_cast<llama_token>(std::max_element(logits, logits + vocab_n) - logits);
            if (llama_vocab_is_eog(v, best)) {
                stop = "eog";
                break;
            }
            text += piece(v, best);
            bool hit_stop = false;
            for (const auto &ss : stop_seqs) {
                if (!ss.empty() && text.size() >= ss.size() &&
                    text.compare(text.size() - ss.size(), ss.size(), ss) == 0) {
                    text.resize(text.size() - ss.size());
                    stop = "stop_seq";
                    hit_stop = true;
                    break;
                }
            }
            if (hit_stop) break;
            if (step + 1 < max_tokens) {
                forward_batch(ctx, h, &best, 1, n + step);
            }
        }
        res["text"] = std::move(text);
        res["finish_reason"] = stop;
    }

    if (h.swap) res["swap_applied"] = h.swap_applied;
    if (!h.steers.empty()) res["steer_edits"] = h.steer_edits;
    if (h.probe && !h.probe_scores.empty()) {
        double sum = 0.0;
        float mn = h.probe_scores[0], mx = h.probe_scores[0];
        for (float sc : h.probe_scores) {
            sum += sc;
            mn = std::min(mn, sc);
            mx = std::max(mx, sc);
        }
        res["probe_first"] = h.probe_scores[0];
        res["probe_mean"] = static_cast<float>(sum / h.probe_scores.size());
        res["probe_min"] = mn;
        res["probe_max"] = mx;
    }

    h.n = 0;
    return res;
}

static ggml_backend_dev_t pick_device(const std::string &req_name) {
    if (req_name != "auto") {
        auto *d = ggml_backend_dev_by_name(req_name.c_str());
        require(d != nullptr, "requested GPU device not found");
        return d;
    }
    const size_t count = ggml_backend_dev_count();
    ggml_backend_dev_t best = nullptr;
    size_t best_mem = 0;
    for (size_t i = 0; i < count; ++i) {
        auto *d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
        size_t free_b = 0, total_b = 0;
        ggml_backend_dev_memory(d, &free_b, &total_b);
        if (!best || total_b > best_mem) {
            best = d;
            best_mem = total_b;
        }
    }
    if (!best) best = ggml_backend_dev_by_name("Vulkan1");
    if (!best) best = ggml_backend_dev_by_name("Vulkan0");
    require(best != nullptr, "no GPU device available");
    return best;
}

int main(int argc, char **argv) {
    if (argc < 6 || argc > 7) {
        std::cerr << "Usage: plato-engine MODEL RUNTIME DEVICE REQUESTS.json RESULTS.json [BINARY_OUT.f32]\n"
                  << "  DEVICE: auto | Vulkan1 | Vulkan0 | ...\n"
                  << "  Use '- -' for JSONL streaming mode.\n";
        return 2;
    }
    try {
        const std::string model_path = argv[1];
        const std::string runtime_dir = argv[2];
        const std::string device_req = argv[3];
        const std::string req_path = argv[4];
        const std::string out_path = argv[5];
        const std::string bin_path = (argc == 7) ? argv[6] : "";
        const bool stream = (req_path == "-" && out_path == "-");

        ggml_backend_load_all_from_path(runtime_dir.c_str());
        llama_backend_init();

        auto *device = pick_device(device_req);
        ggml_backend_dev_t devices[] = {device, nullptr};

        auto mp = llama_model_default_params();
        mp.n_gpu_layers = -1;
        mp.split_mode = LLAMA_SPLIT_MODE_NONE;
        mp.devices = devices;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(model_path.c_str(), mp), llama_model_free);
        require(bool(model), "failed to load GGUF model");

        Hook hook;
        auto cp = llama_context_default_params();
        cp.n_ctx = kPromptLimit + kGenLimit;
        cp.n_batch = kBatchSize;
        cp.n_ubatch = kBatchSize;
        cp.n_threads = 8;
        cp.n_threads_batch = 8;
        cp.cb_eval = cb_eval;
        cp.cb_eval_user_data = &hook;

        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), cp), llama_free);
        require(bool(ctx), "failed to create llama context");

        const auto *vocab = llama_model_get_vocab(model.get());
        std::ofstream bin_stream;
        if (!bin_path.empty()) {
            bin_stream.open(bin_path, std::ios::binary | std::ios::trunc);
            require(bool(bin_stream), "cannot open binary output file");
        }

        if (stream) {
            std::cout << json({
                {"ready", true},
                {"device", ggml_backend_dev_name(device)},
                {"device_desc", ggml_backend_dev_description(device)}
            }).dump() << std::endl;
            std::string line;
            while (std::getline(std::cin, line)) {
                if (line.empty()) continue;
                try {
                    auto res = run_request(ctx.get(), vocab, hook, json::parse(line), bin_path.empty() ? nullptr : &bin_stream);
                    std::cout << res.dump(-1, ' ', false, json::error_handler_t::replace) << std::endl;
                } catch (const std::exception &e) {
                    hook.n = 0;
                    std::cout << json({{"error", e.what()}}).dump() << std::endl;
                }
            }
        } else {
            std::ifstream in(req_path);
            require(bool(in), "cannot open requests file");
            json requests = json::parse(in);
            require(requests.is_array(), "requests must be a JSON array");
            json out = {
                {"model", model_path},
                {"device", ggml_backend_dev_name(device)},
                {"device_desc", ggml_backend_dev_description(device)},
                {"results", json::array()}
            };
            for (const auto &r : requests) {
                try {
                    out["results"].push_back(run_request(ctx.get(), vocab, hook, r, bin_path.empty() ? nullptr : &bin_stream));
                } catch (const std::exception &e) {
                    hook.n = 0;
                    out["results"].push_back({{"id", r.value("id", json(nullptr))}, {"error", e.what()}});
                }
            }
            if (bin_stream.is_open()) bin_stream.close();
            std::ofstream out_f(out_path, std::ios::binary | std::ios::trunc);
            require(bool(out_f), "cannot open results file");
            out_f << out.dump(-1, ' ', false, json::error_handler_t::replace) << "\n";
        }

        ctx.reset();
        model.reset();
        llama_backend_free();
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "plato-engine error: " << e.what() << "\n";
        return 1;
    }
}
