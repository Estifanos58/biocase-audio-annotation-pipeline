#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <vector>
#include <iostream>
#include <fstream>
#include <string>
#include <sstream>
#include <iomanip>

#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif

#include "edge-impulse-sdk/classifier/ei_run_classifier.h"

// Buffer for raw audio samples (float32, 32kHz, mono, 48000 samples = 1.5s)
static float s_features[EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE];

// Callback function to feed raw samples to Edge Impulse DSP pipeline
static int get_signal_data(size_t offset, size_t length, float *out_ptr) {
    for (size_t i = 0; i < length; i++) {
        out_ptr[i] = s_features[offset + i];
    }
    return EIDSP_OK;
}

// Print model metadata in JSON format
static void print_model_info() {
    std::cout << "{"
              << "\"status\":\"ok\","
              << "\"project_id\":" << EI_CLASSIFIER_PROJECT_ID << ","
              << "\"project_name\":\"" << EI_CLASSIFIER_PROJECT_NAME << "\","
              << "\"deploy_version\":" << EI_CLASSIFIER_PROJECT_DEPLOY_VERSION << ","
              << "\"frequency_hz\":" << EI_CLASSIFIER_FREQUENCY << ","
              << "\"raw_sample_count\":" << EI_CLASSIFIER_RAW_SAMPLE_COUNT << ","
              << "\"duration_sec\":" << std::fixed << std::setprecision(4) 
              << ((double)EI_CLASSIFIER_RAW_SAMPLE_COUNT / (double)EI_CLASSIFIER_FREQUENCY) << ","
              << "\"dsp_input_frame_size\":" << EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE << ","
              << "\"nn_input_frame_size\":" << EI_CLASSIFIER_NN_INPUT_FRAME_SIZE << ","
              << "\"slices_per_window\":" << EI_CLASSIFIER_SLICES_PER_MODEL_WINDOW << ","
              << "\"slice_size\":" << EI_CLASSIFIER_SLICE_SIZE << ","
              << "\"label_count\":" << EI_CLASSIFIER_LABEL_COUNT << ","
              << "\"categories\":[";
    for (size_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        if (i > 0) std::cout << ",";
        std::cout << "\"" << ei_classifier_inferencing_categories[i] << "\"";
    }
    std::cout << "]}" << std::endl;
}

// Format and output inference results as a single JSON line
static void print_inference_json(int64_t window_id, const ei_impulse_result_t &result, EI_IMPULSE_ERROR res) {
    if (res != EI_IMPULSE_OK) {
        std::cout << "{\"window_id\":" << window_id
                  << ",\"status\":\"error\",\"error_code\":" << res
                  << ",\"error\":\"run_classifier failed\"}\n";
        std::cout.flush();
        return;
    }

    float max_val = -1.0f;
    int max_idx = -1;
    const char* max_label = "unknown";

    std::ostringstream scores_json;
    scores_json << "{";
    for (size_t ix = 0; ix < EI_CLASSIFIER_LABEL_COUNT; ix++) {
        const char* label = ei_classifier_inferencing_categories[ix];
        float val = result.classification[ix].value;
        if (ix > 0) scores_json << ",";
        scores_json << "\"" << label << "\":" << std::fixed << std::setprecision(8) << val;

        if (val > max_val) {
            max_val = val;
            max_idx = (int)ix;
            max_label = label;
        }
    }
    scores_json << "}";

    double dsp_ms = (double)result.timing.dsp_us / 1000.0;
    double class_ms = (double)result.timing.classification_us / 1000.0;
    double anomaly_ms = (double)result.timing.anomaly_us / 1000.0;

    std::cout << "{"
              << "\"window_id\":" << window_id << ","
              << "\"status\":\"ok\","
              << "\"winning_index\":" << max_idx << ","
              << "\"winning_class\":\"" << max_label << "\","
              << "\"winning_score\":" << std::fixed << std::setprecision(8) << max_val << ","
              << "\"scores\":" << scores_json.str() << ","
              << "\"timing\":{"
              << "\"dsp_ms\":" << std::fixed << std::setprecision(3) << dsp_ms << ","
              << "\"classification_ms\":" << std::fixed << std::setprecision(3) << class_ms << ","
              << "\"anomaly_ms\":" << std::fixed << std::setprecision(3) << anomaly_ms
              << "}"
              << "}\n";
    std::cout.flush();
}

// Execute single 1.5s window inference
static EI_IMPULSE_ERROR run_single_window(ei_impulse_result_t &result) {
    signal_t signal;
    signal.total_length = EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE;
    signal.get_data = &get_signal_data;
    return run_classifier(&signal, &result, false);
}

// Process stdin stream of windows in binary format
// Packet format: [int32_t window_id, uint32_t sample_count, float samples[sample_count]]
static int run_streaming_mode() {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
#endif

    run_classifier_init();

    while (true) {
        int32_t window_id = 0;
        uint32_t sample_count = 0;

        size_t r1 = fread(&window_id, sizeof(int32_t), 1, stdin);
        if (r1 != 1) {
            // EOF reached cleanly
            break;
        }

        if (window_id < 0) {
            // Signal to terminate
            break;
        }

        size_t r2 = fread(&sample_count, sizeof(uint32_t), 1, stdin);
        if (r2 != 1) {
            std::cout << "{\"window_id\":" << window_id
                      << ",\"status\":\"error\",\"error\":\"Failed to read sample_count header\"}\n";
            std::cout.flush();
            break;
        }

        if (sample_count != EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE) {
            std::cout << "{\"window_id\":" << window_id
                      << ",\"status\":\"error\",\"error\":\"Invalid sample_count. Expected "
                      << EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE << ", got " << sample_count << "\"}\n";
            std::cout.flush();
            // Drain remaining bytes if any
            std::vector<char> skip_buf(sample_count * sizeof(float));
            fread(skip_buf.data(), 1, skip_buf.size(), stdin);
            continue;
        }

        size_t r3 = fread(s_features, sizeof(float), EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE, stdin);
        if (r3 != EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE) {
            std::cout << "{\"window_id\":" << window_id
                      << ",\"status\":\"error\",\"error\":\"Premature EOF reading float32 samples\"}\n";
            std::cout.flush();
            break;
        }

        ei_impulse_result_t result;
        EI_IMPULSE_ERROR res = run_single_window(result);
        print_inference_json(window_id, result, res);
    }

    return 0;
}

// Read raw binary float32 file and classify
static int run_file_mode(const char *path, int64_t window_id = 0) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        std::cerr << "{\"status\":\"error\",\"error\":\"Cannot open file: " << path << "\"}\n";
        return 1;
    }

    fseek(f, 0, SEEK_END);
    long file_size = ftell(f);
    fseek(f, 0, SEEK_SET);

    size_t expected_bytes = EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE * sizeof(float);
    if ((size_t)file_size < expected_bytes) {
        std::cerr << "{\"status\":\"error\",\"error\":\"File too small. Expected at least "
                  << expected_bytes << " bytes, got " << file_size << "\"}\n";
        fclose(f);
        return 1;
    }

    size_t read_samples = fread(s_features, sizeof(float), EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE, f);
    fclose(f);

    if (read_samples != EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE) {
        std::cerr << "{\"status\":\"error\",\"error\":\"Failed to read expected float samples\"}\n";
        return 1;
    }

    run_classifier_init();
    ei_impulse_result_t result;
    EI_IMPULSE_ERROR res = run_single_window(result);
    print_inference_json(window_id, result, res);

    return (res == EI_IMPULSE_OK) ? 0 : 1;
}

// Basic WAV parser supporting 16-bit PCM and 32-bit float mono 32kHz
static int run_wav_mode(const char *path) {
    std::ifstream wav(path, std::ios::binary);
    if (!wav.is_open()) {
        std::cerr << "{\"status\":\"error\",\"error\":\"Cannot open WAV file: " << path << "\"}\n";
        return 1;
    }

    char chunk_id[4];
    uint32_t chunk_size = 0;
    char format[4];

    wav.read(chunk_id, 4);
    wav.read(reinterpret_cast<char*>(&chunk_size), 4);
    wav.read(format, 4);

    if (std::string(chunk_id, 4) != "RIFF" || std::string(format, 4) != "WAVE") {
        std::cerr << "{\"status\":\"error\",\"error\":\"Not a valid RIFF/WAVE file\"}\n";
        return 1;
    }

    uint16_t audio_format = 0;
    uint16_t num_channels = 0;
    uint32_t sample_rate = 0;
    uint16_t bits_per_sample = 0;
    uint32_t data_size = 0;
    std::vector<float> audio_samples;

    while (wav.read(chunk_id, 4) && wav.read(reinterpret_cast<char*>(&chunk_size), 4)) {
        std::string tag(chunk_id, 4);
        if (tag == "fmt ") {
            wav.read(reinterpret_cast<char*>(&audio_format), 2);
            wav.read(reinterpret_cast<char*>(&num_channels), 2);
            wav.read(reinterpret_cast<char*>(&sample_rate), 4);
            uint32_t byte_rate; wav.read(reinterpret_cast<char*>(&byte_rate), 4);
            uint16_t block_align; wav.read(reinterpret_cast<char*>(&block_align), 2);
            wav.read(reinterpret_cast<char*>(&bits_per_sample), 2);
            if (chunk_size > 16) {
                wav.seekg(chunk_size - 16, std::ios::cur);
            }
        } else if (tag == "data") {
            data_size = chunk_size;
            if (audio_format == 1 && bits_per_sample == 16) {
                // 16-bit PCM (preserve native [-32768.0, 32767.0] scale expected by Edge Impulse MFE DSP)
                size_t num_s = data_size / (sizeof(int16_t) * num_channels);
                audio_samples.resize(num_s);
                std::vector<int16_t> pcm(num_s * num_channels);
                wav.read(reinterpret_cast<char*>(pcm.data()), data_size);
                for (size_t i = 0; i < num_s; i++) {
                    // Average channels if multi-channel
                    float sum = 0.0f;
                    for (int c = 0; c < num_channels; c++) {
                        sum += (float)pcm[i * num_channels + c];
                    }
                    audio_samples[i] = sum / (float)num_channels;
                }
            } else if (audio_format == 3 && bits_per_sample == 32) {
                // 32-bit float (scale normalized [-1.0, 1.0] to 16-bit PCM scale [-32768.0, 32767.0])
                size_t num_s = data_size / (sizeof(float) * num_channels);
                audio_samples.resize(num_s);
                std::vector<float> raw(num_s * num_channels);
                wav.read(reinterpret_cast<char*>(raw.data()), data_size);
                for (size_t i = 0; i < num_s; i++) {
                    float sum = 0.0f;
                    for (int c = 0; c < num_channels; c++) {
                        sum += raw[i * num_channels + c] * 32768.0f;
                    }
                    audio_samples[i] = sum / (float)num_channels;
                }
            } else {
                std::cerr << "{\"status\":\"error\",\"error\":\"Unsupported WAV audio format: "
                          << audio_format << ", bits: " << bits_per_sample << "\"}\n";
                return 1;
            }
            break;
        } else {
            wav.seekg(chunk_size, std::ios::cur);
        }
    }

    if (sample_rate != EI_CLASSIFIER_FREQUENCY) {
        std::cerr << "{\"status\":\"error\",\"error\":\"WAV sample rate must be "
                  << EI_CLASSIFIER_FREQUENCY << " Hz, got " << sample_rate << " Hz\"}\n";
        return 1;
    }

    if (audio_samples.size() < EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE) {
        std::cerr << "{\"status\":\"error\",\"error\":\"WAV audio duration shorter than 1.5s window\"}\n";
        return 1;
    }

    // Process first 1.5s window (or multiple)
    memcpy(s_features, audio_samples.data(), EI_CLASSIFIER_DSP_INPUT_FRAME_SIZE * sizeof(float));

    run_classifier_init();
    ei_impulse_result_t result;
    EI_IMPULSE_ERROR res = run_single_window(result);
    print_inference_json(0, result, res);

    return (res == EI_IMPULSE_OK) ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        std::cerr << "Usage:\n"
                  << "  " << argv[0] << " --info                   Print model metadata JSON\n"
                  << "  " << argv[0] << " --stream                 Run binary streaming mode over stdin/stdout\n"
                  << "  " << argv[0] << " <raw_float32_file>       Classify single 48000 float32 window\n"
                  << "  " << argv[0] << " --wav <wav_file>         Classify 32kHz mono WAV file\n";
        return 1;
    }

    std::string arg = argv[1];
    if (arg == "--info" || arg == "-v" || arg == "--metadata") {
        print_model_info();
        return 0;
    } else if (arg == "--stream" || arg == "-s") {
        return run_streaming_mode();
    } else if (arg == "--wav" && argc >= 3) {
        return run_wav_mode(argv[2]);
    } else {
        // Assume file path
        std::string ext = "";
        size_t dot = arg.find_last_of('.');
        if (dot != std::string::npos) {
            ext = arg.substr(dot);
        }
        if (ext == ".wav" || ext == ".WAV") {
            return run_wav_mode(arg.c_str());
        } else {
            return run_file_mode(arg.c_str());
        }
    }
}
