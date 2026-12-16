// One independent Qwen forward per request. No sampling or prompt construction here.
// The controller sees only logits for the six allowed instruction tokens.
#include <llama.h>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include <stdexcept>

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto *m = llama_model_load_from_file(argv[1], mp);
    if (!m) return 3;
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = 1024;
    cp.n_threads = cp.n_threads_batch = 4;
    auto *c = llama_init_from_model(m, cp);
    if (!c) return 4;
    auto *v = llama_model_get_vocab(m);
    auto *b = llama_batch_ext_init(c);
    auto token = [v](char ch) {
        llama_token t;
        if (llama_tokenize(v, &ch, 1, &t, 1, false, false) != 1)
            throw std::runtime_error("expected one token per instruction");
        return t;
    };
    std::cout << std::setprecision(10);
    std::cout << llama_model_n_params(m) << " " << llama_model_n_layer(m)
              << " " << llama_model_n_embd(m) << " " << llama_vocab_n_tokens(v)
              << " " << llama_model_n_head(m) << " " << llama_model_n_head_kv(m) << std::endl;
    int bytes, target;
    while (std::cin >> bytes >> target) {
        if (bytes < 1 || bytes > 16000 || target < 1 || target > 1000) return 5;
        std::cin.get();
        std::string s(bytes, ' ');
        if (!std::cin.read(s.data(), bytes)) return 6;
        std::vector<llama_token> ids(2048);
        int n = llama_tokenize(v, s.data(), bytes, ids.data(), ids.size(), true, true);
        if (n <= 0 || n > target) {
            std::cout << "overflow " << n << std::endl;
            continue;
        }
        ids.resize(n);
        ids.insert(ids.begin(), target - n, token('\n'));
        llama_memory_clear(llama_get_memory(c), true);
        int from = 0;
        for (int i=0; i<4; ++i) {
            llama_batch_ext_clear(b);
            for (int at=from; at<(int)ids.size(); ++at) {
                auto k = llama_batch_ext_add_token(b, 0, ids[at]);
                if (k < 0) return 7;
                llama_batch_ext_set_pos(b, k, &at);
                llama_batch_ext_set_output_logits(b, k, at+1==(int)ids.size());
            }
            if (llama_process(c, LLAMA_PROCESS_TYPE_DECODE, b)) return 8;
            const float *p = llama_get_logits_ith(c, -1);
            std::cout << n;
            for (char ch='1'; ch<='6'; ++ch) std::cout << " " << p[token(ch)];
            std::cout << std::endl;
            char ch;
            if (!(std::cin >> ch) || ch < '1' || ch > '6') return 9;
            from = ids.size();
            ids.push_back(token(ch));
        }
    }
    llama_batch_ext_free(b);
    llama_free(c);
    llama_model_free(m);
    llama_backend_free();
}
