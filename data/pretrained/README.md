# Official general-image SR baseline

`RealESRGAN_x2plus.pth` is the [official v0.2.1 release asset](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.1), 67,061,725 bytes. SHA-256: `49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb`. This is pretrained general-image SR, not a license-plate or meter-specific checkpoint.

`RealESRGAN_x2plus.provenance.json` records source URLs, pinned source commits, licenses, file hashes and static checkpoint inspection. The release API did not expose a publisher checksum; the recorded hash verifies the exact downloaded official artifact across later uses.

The [official inference configuration](https://github.com/xinntao/Real-ESRGAN/blob/a4abfb2979a7bbff3f69f58f58ae324608821e27/inference_realesrgan.py) uses `RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=2)`.

Architecture references in `upstream/` are downloaded source text, not imported or executed. [BasicSR RRDBNet](https://github.com/XPixelGroup/BasicSR/blob/8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a/basicsr/archs/rrdbnet_arch.py) uses pixel-unshuffle 2 for x2, a 23-RRDB body, and two nearest-neighbor x2 upsampling stages. Its first convolution therefore has 12 input channels. Spatial inputs must be even or padded and cropped appropriately.

Static ZIP/pickle opcode inspection found outer key `params_ema` and parameter names such as `conv_first.weight`, `body.0.rdb1.conv1.weight`. This inspection used `zipfile` and `pickletools.genops`; no checkpoint unpickling, Torch process or GPU inference was performed by the downloader.

The Real-ESRGAN repository supplies BSD-3-Clause; its notice is retained as `upstream/Real-ESRGAN_LICENSE.txt`. The pinned BasicSR source supplies Apache-2.0, retained as `upstream/BasicSR_LICENSE.txt`. Retain these notices with any copied/adapted upstream source.

```powershell
.venv/Scripts/python.exe -m meterread.preparation.download_realesrgan
```

The download script verifies the weight hash, supports partial-download resume and limits the model download to 70 MB. It downloads references as inert files and does not install or execute the upstream packages.
