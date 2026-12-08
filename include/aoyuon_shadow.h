#ifndef AOYUON_SHADOW_H
#define AOYUON_SHADOW_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AOYUON_ROOT 0xFFFFu

/* 构建 additive tree mask：0.0 可见，-inf 不可见。
 * out 长度必须为 n * (past_len + n)，行主序。返回 0 成功。 */
int aoyuon_tree_mask(const uint16_t *parents, uint32_t n, uint32_t past_len, float *out);

/* 贪心树验证：接受根→叶前缀。
 * 返回 0 成功，结果写入 out_accepted_len / out_bonus / out_discarded。 */
int aoyuon_verify_tree(const uint32_t *tokens, const uint16_t *parents, uint32_t n,
                       uint32_t root_token, const uint32_t *main_top1,
                       uint32_t *out_accepted_len, uint32_t *out_bonus,
                       uint32_t *out_discarded);

#ifdef __cplusplus
}
#endif

#endif /* AOYUON_SHADOW_H */
