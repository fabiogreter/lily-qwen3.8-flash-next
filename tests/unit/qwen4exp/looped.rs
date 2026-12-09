use super::*;
use crate::qwen4exp::looped::execution_schedule;

#[test]
fn looped_schedule_has_distinct_logical_visits_and_frozen_prelude_coda() {
    assert_eq!(execution_schedule(1), (0..48).collect::<Vec<_>>());
    for passes in [2, 3, 8] {
        let schedule = execution_schedule(passes);
        assert_eq!(schedule.len(), 32 + 16 * passes);
        assert_eq!(&schedule[..16], &(0..16).collect::<Vec<_>>());
        for p in 0..passes {
            assert_eq!(
                &schedule[16 + p * 16..32 + p * 16],
                &(16..32).collect::<Vec<_>>()
            );
        }
        assert_eq!(&schedule[16 + passes * 16..], &(32..48).collect::<Vec<_>>());
    }
}

#[test]
fn looped_session_budget_counts_repeated_qsa_and_recurrent_states() {
    let mut cfg = Qwen4ExpConfig::from_json(include_bytes!(
        "../../goldens/qwen4exp_config_l4_vision.json"
    ))
    .unwrap();
    cfg.num_hidden_layers = 48;
    cfg.layer_types = (0..48)
        .map(|i| {
            if i % 4 == 3 {
                super::super::config::LayerType::FullAttention
            } else {
                super::super::config::LayerType::LinearAttention
            }
        })
        .collect();
    let base = cfg.layer_types.clone();
    let looped: Vec<_> = execution_schedule(2).iter().map(|i| base[*i]).collect();
    let size = |layers: &[_], tokens, cp| {
        session_bytes_for_layers(&cfg, false, KvFormat::Q8, tokens, cp, layers).unwrap()
    };
    let (short, long) = (8192, 16384);
    assert_eq!(
        (size(&looped, long, 0) - size(&looped, short, 0)) * 3,
        (size(&base, long, 0) - size(&base, short, 0)) * 4
    );
    let extra_snapshot = (cfg.linear_num_value_heads
        * GDN_HEAD_DIM
        * GDN_HEAD_DIM
        * GDN_STATE_DTYPE.size()
        + cfg.gdn_conv_channels()
            * (cfg.linear_conv_kernel_dim - 1)
            * DType::BF16.size()) as u64
        * 12;
    assert_eq!(
        (size(&looped, long, 1) - size(&looped, long, 0))
            - (size(&base, long, 1) - size(&base, long, 0)),
        extra_snapshot
    );
    assert_eq!(
        size(&base, long, 2),
        session_bytes(&cfg, false, KvFormat::Q8, long, 2).unwrap()
    );
}
