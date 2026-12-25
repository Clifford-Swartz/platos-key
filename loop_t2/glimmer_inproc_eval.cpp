// Zero-network, zero-socket in-process batch evaluator linking directly to `libllama-server-impl.so`!
// Executes exact `/v1/chat/completions` payloads (including Jinja Harmony template, DFlash-2 16-tok
// speculative decoding, backend sampling, and full timings) via file JSONL I/O.

#include "arg.h"
#include "common.h"
#include "llama.h"
#include "log.h"
#include "server-context.h"

#include <chrono>
#include <clocale>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    std::string in_jsonl;
    std::string out_jsonl;
    std::vector<char *> llama_argv;
    llama_argv.push_back(argv[0]);

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--batch-in") == 0 && i + 1 < argc) {
            in_jsonl = argv[++i];
        } else if (std::strcmp(argv[i], "--batch-out") == 0 && i + 1 < argc) {
            out_jsonl = argv[++i];
        } else {
            llama_argv.push_back(argv[i]);
        }
    }

    if (in_jsonl.empty() || out_jsonl.empty()) {
        std::fprintf(stderr, "Usage: %s --batch-in <req.jsonl> --batch-out <res.jsonl> [llama-server args...]\n", argv[0]);
        return 2;
    }

    common_params params;
    common_init();
    int largc = (int) llama_argv.size();
    if (!common_params_parse(largc, llama_argv.data(), params, LLAMA_EXAMPLE_SERVER)) {
        std::fprintf(stderr, "common_params_parse failed\n");
        return 1;
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    server_context ctx_server;
    server_routes  routes(params, ctx_server);
    routes.init_routes();

    if (!ctx_server.load_model(params)) {
        std::fprintf(stderr, "ctx_server.load_model failed\n");
        llama_backend_free();
        return 1;
    }
    routes.update_meta(ctx_server);

    std::thread loop_thr([&]() {
        ctx_server.start_loop();
    });

    std::ifstream fin(in_jsonl);
    std::ofstream fout(out_jsonl);
    if (!fin.is_open() || !fout.is_open()) {
        std::fprintf(stderr, "Failed to open batch in/out files\n");
        ctx_server.terminate();
        loop_thr.join();
        llama_backend_free();
        return 1;
    }

    const std::function<bool()> never_stop = []() { return false; };
    std::string line;
    int idx = 0;

    while (std::getline(fin, line)) {
        if (line.empty()) {
            continue;
        }
        auto t0 = std::chrono::steady_clock::now();
        server_http_req req { {}, {}, "/v1/chat/completions", "", line, {}, never_stop };
        auto res = routes.post_chat_completions(req);
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        json out_obj;
        out_obj["idx"]    = idx;
        out_obj["wall_s"] = dt;
        out_obj["status"] = res ? res->status : 500;
        try {
            out_obj["body"] = (res && !res->data.empty()) ? json::parse(res->data) : json::object();
        } catch (...) {
            out_obj["body"] = json::object();
            out_obj["raw_err"] = res ? res->data : "null_res";
        }

        fout << out_obj.dump() << "\n";
        fout.flush();

        int ctok = 0;
        double tps = 0.0;
        try {
            const auto & b = out_obj["body"];
            if (b.contains("usage") && b["usage"].contains("completion_tokens")) {
                ctok = b["usage"]["completion_tokens"].get<int>();
            }
            if (b.contains("timings") && b["timings"].contains("predicted_per_second")) {
                tps = b["timings"]["predicted_per_second"].get<double>();
            }
        } catch (...) {}

        std::fprintf(stdout, "[inproc-req %02d] status=%d | tok=%d | %.2fs (%.1f tok/s)\n",
                     idx, out_obj["status"].get<int>(), ctok, dt, tps);
        std::fflush(stdout);
        ++idx;
    }

    ctx_server.terminate();
    loop_thr.join();
    llama_backend_free();
    return 0;
}
