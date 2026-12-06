# Lệnh chạy Kaggle (`tinyurl.com/mng2k5`)

> Bật **Accelerator: `GPU T4 x 2`** và **Internet: `On`** trước khi chạy.
> Trỏ `tinyurl.com/mng2k5` về: `https://raw.githubusercontent.com/ducmanh-jr/Multi-Agent_RAG/main/kaggle/boot.sh`

## 1. Chạy nhánh `main`
```bash
!curl -sL tinyurl.com/mng2k5|sh
```

## 2. Chạy nhánh `develop`
```bash
!curl -sL tinyurl.com/mng2k5|sh -s d
```

## 3. Chạy nhánh khác (Công thức + Ví dụ)

**Công thức:**
```bash
!curl -sL tinyurl.com/mng2k5|sh -s <MA_HOAC_TEN_NHANH>
```

**Phím tắt:** `m` = `main` · `d` = `develop` · `dm` = `dev/ducmanh` · `dmc` = `dev/ducmanh-conti` · `tm` = `tatmanh` · `r` = `refactor/assistant-core-reconstruction` · `aa` = `animotion-agent` · `e1` = `experiment/model-training` · `e2` = `experiment/training-round-2`

**Ví dụ:**
```bash
!curl -sL tinyurl.com/mng2k5|sh -s dm   # chạy nhánh dev/ducmanh
!curl -sL tinyurl.com/mng2k5|sh -s tm   # chạy nhánh tatmanh
!curl -sL tinyurl.com/mng2k5|sh -s dmc  # chạy nhánh dev/ducmanh-conti
```
