#include <stddef.h>
#include <stdint.h>

#include "libvmaf/model.h"
#include "read_json_model.h"

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    if (size < 1 || size > (1 << 20))
        return 0;

    VmafModelConfig cfg = { .name = "fuzz", .flags = data[0] & 7 };
    const char *json = (const char *) data + 1;
    const int len = (int) (size - 1);

    if (data[0] & 8) {
        VmafModel *model = NULL;
        VmafModelCollection *collection = NULL;
        if (!vmaf_read_json_model_collection_from_buffer(&model, &collection, &cfg, json, len)) {
            vmaf_model_collection_destroy(collection);
            vmaf_model_destroy(model);
        }
    } else {
        VmafModel *model = NULL;
        if (!vmaf_read_json_model_from_buffer(&model, &cfg, json, len))
            vmaf_model_destroy(model);
    }
    return 0;
}
