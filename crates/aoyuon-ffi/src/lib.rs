//! C ABI：把 `aoyuon-core` 的树 mask 与贪心验证暴露给 C/C++ 引擎。
//!
//! 约定：
//! - 父节点下标用 `u16`，`0xFFFF` 表示虚拟根；
//! - 返回 0 成功，负数为错误码；
//! - 所有缓冲区由调用方分配，长度见各函数注释。

#![warn(missing_docs)]

use std::os::raw::c_int;

use aoyuon_core::{build_tree_mask, verify_greedy, CandidateTree};

/// 父节点中表示“虚拟根”的哨兵值。
pub const AOYUON_ROOT: u16 = u16::MAX;

/// 错误：空指针。
pub const AOYUON_ERR_NULL: c_int = -1;
/// 错误：父节点不是拓扑序（必须 < 当前节点）。
pub const AOYUON_ERR_TOPOLOGY: c_int = -2;
/// 错误：树 mask 构建失败。
pub const AOYUON_ERR_MASK: c_int = -3;
/// 错误：候选树构建或验证失败。
pub const AOYUON_ERR_VERIFY: c_int = -4;

/// 构建 additive tree mask（`0.0` 可见，`-inf` 不可见）。
///
/// - `parents`：长度 `n` 的父节点数组，`AOYUON_ROOT` 表示虚拟根；
/// - `past_len`：历史前缀长度；
/// - `out`：长度必须为 `n * (past_len + n)` 的 f32 缓冲区（行主序）。
///
/// 返回 0 成功。
///
/// # Safety
///
/// `parents` 与 `out` 必须指向对应长度的有效内存。
#[no_mangle]
pub unsafe extern "C" fn aoyuon_tree_mask(
    parents: *const u16,
    n: u32,
    past_len: u32,
    out: *mut f32,
) -> c_int {
    if parents.is_null() || out.is_null() {
        return AOYUON_ERR_NULL;
    }
    let n = n as usize;
    let parents = std::slice::from_raw_parts(parents, n);
    let mut converted = Vec::with_capacity(n);
    for (i, &p) in parents.iter().enumerate() {
        if p == AOYUON_ROOT {
            converted.push(usize::MAX);
        } else if (p as usize) < i {
            converted.push(p as usize);
        } else {
            return AOYUON_ERR_TOPOLOGY;
        }
    }
    let mask = match build_tree_mask(&converted, past_len as usize) {
        Ok(m) => m,
        Err(_) => return AOYUON_ERR_MASK,
    };
    std::ptr::copy_nonoverlapping(mask.as_ptr(), out, mask.len());
    0
}

/// 贪心树验证。
///
/// - `tokens` / `parents`：长度 `n` 的候选树（拓扑序）；
/// - `root_token`：主槽位在已提交前缀末尾的 argmax；
/// - `main_top1`：长度 `n`，主槽位在每个节点位置的 argmax；
/// - `out_accepted_len` / `out_bonus` / `out_discarded`：输出。
///
/// 返回 0 成功。
///
/// # Safety
///
/// 所有指针必须指向对应长度的有效内存。
#[no_mangle]
pub unsafe extern "C" fn aoyuon_verify_tree(
    tokens: *const u32,
    parents: *const u16,
    n: u32,
    root_token: u32,
    main_top1: *const u32,
    out_accepted_len: *mut u32,
    out_bonus: *mut u32,
    out_discarded: *mut u32,
) -> c_int {
    if tokens.is_null() || parents.is_null() || main_top1.is_null() {
        return AOYUON_ERR_NULL;
    }
    if out_accepted_len.is_null() || out_bonus.is_null() || out_discarded.is_null() {
        return AOYUON_ERR_NULL;
    }
    let n = n as usize;
    let tokens = std::slice::from_raw_parts(tokens, n);
    let parents = std::slice::from_raw_parts(parents, n);
    let main_top1 = std::slice::from_raw_parts(main_top1, n);

    let mut tree = CandidateTree::new();
    for (i, (&token, &parent)) in tokens.iter().zip(parents.iter()).enumerate() {
        let parent = if parent == AOYUON_ROOT {
            usize::MAX
        } else if (parent as usize) < i {
            parent as usize
        } else {
            return AOYUON_ERR_TOPOLOGY;
        };
        if tree.push(token, parent, 0.0).is_err() {
            return AOYUON_ERR_VERIFY;
        }
    }

    let plan = match verify_greedy(&tree, root_token, main_top1) {
        Ok(p) => p,
        Err(_) => return AOYUON_ERR_VERIFY,
    };
    *out_accepted_len = plan.accepted_len() as u32;
    *out_bonus = plan.bonus_token;
    *out_discarded = plan.discarded_nodes as u32;
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tree_mask_matches_core() {
        let parents = [AOYUON_ROOT, AOYUON_ROOT, 0];
        let mut out = vec![0.0f32; 3 * (2 + 3)];
        let rc = unsafe { aoyuon_tree_mask(parents.as_ptr(), 3, 2, out.as_mut_ptr()) };
        assert_eq!(rc, 0);
        // 兄弟 1 与 2 互不可见，祖先 0 对 2 可见
        assert!(out[1 * 5 + 4] < 0.0);
        assert!(out[2 * 5 + 3] < 0.0);
        assert_eq!(out[2 * 5 + 2], 0.0);
    }

    #[test]
    fn verify_accepts_prefix() {
        let tokens = [10u32, 11, 12];
        let parents = [AOYUON_ROOT, AOYUON_ROOT, 0];
        let main_top1 = [11u32, 0, 99];
        let mut acc = 0u32;
        let mut bonus = 0u32;
        let mut disc = 0u32;
        let rc = unsafe {
            aoyuon_verify_tree(
                tokens.as_ptr(),
                parents.as_ptr(),
                3,
                10,
                main_top1.as_ptr(),
                &mut acc,
                &mut bonus,
                &mut disc,
            )
        };
        assert_eq!(rc, 0);
        assert_eq!(acc, 1); // 10 被接受，节点 0 的子节点里没有 11
        assert_eq!(bonus, 11);
        assert_eq!(disc, 2);
    }

    #[test]
    fn rejects_bad_topology() {
        let parents = [1u16];
        let mut out = vec![0.0f32; 1];
        let rc = unsafe { aoyuon_tree_mask(parents.as_ptr(), 1, 0, out.as_mut_ptr()) };
        assert_eq!(rc, AOYUON_ERR_TOPOLOGY);
    }
}
