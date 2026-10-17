"""Download official Real-ESRGAN x2 weights and inert architecture references."""
from meterread.paths import PROJECT_ROOT
from pathlib import Path
from .download_datasets import download

ROOT=PROJECT_ROOT
SHA256='49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb'
REAL='a4abfb2979a7bbff3f69f58f58ae324608821e27'
BASIC='8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a'

def main(argv=None):
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    root=ROOT/'data/pretrained';root.mkdir(parents=True,exist_ok=True)
    url='https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth'
    download(url,root/'RealESRGAN_x2plus.pth',70_000_000,SHA256)
    references={
        'Real-ESRGAN_LICENSE.txt':f'https://raw.githubusercontent.com/xinntao/Real-ESRGAN/{REAL}/LICENSE',
        'Real-ESRGAN_inference.py':f'https://raw.githubusercontent.com/xinntao/Real-ESRGAN/{REAL}/inference_realesrgan.py',
        'BasicSR_LICENSE.txt':f'https://raw.githubusercontent.com/XPixelGroup/BasicSR/{BASIC}/LICENSE.txt',
        'rrdbnet_arch.py':f'https://raw.githubusercontent.com/XPixelGroup/BasicSR/{BASIC}/basicsr/archs/rrdbnet_arch.py',
        'arch_util.py':f'https://raw.githubusercontent.com/XPixelGroup/BasicSR/{BASIC}/basicsr/archs/arch_util.py',
    }
    for name,url in references.items():download(url,root/'upstream'/name,100_000)
    print('Official general-image SR x2 weights verified:',SHA256)
    print('Architecture references downloaded as files only; no import or model execution.')

if __name__=='__main__':main()
