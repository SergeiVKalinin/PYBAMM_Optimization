"""3B input preparation, compatible with the public Type C cohort.

Uses the manifest and bin-averaging convention from Type_C_Analysis.ipynb
at ee2d086949da704137a8ae93cc34c85740eedfca. Reads only electrical samples,
time, endpoint labels and grouping metadata. No downloaded code is run.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import io
import json
import shutil
import time
from urllib.parse import quote
from urllib.request import urlopen
import zipfile

import numpy as np
import pandas as pd

SOURCE_COMMIT='9f4d56da8d8d0bc3bf0f69578693a50a0b4948c1'
COHORT_HASH='87c82ea31baff36fa33ff3115a2c87a184c2ecb9dc1a12687b19577eca901277'
DIRS=['2 Evolutionary Control/results_direct_v2/20261226T171200Z_direct_v2_heavy_7025af/_checkpoints', '2 Evolutionary Control/results_v4/20261226T131216Z_four_grammars_v4_heavy_9a4437/_checkpoints']
SOURCES=[
    (DIRS[1]+'/campaign_12345_fourier_DKL-GA.bundle', 'ba4356ebbfba156ec7cedf860e7a28958e998c23', 36716364),
    (DIRS[1]+'/campaign_12345_fourier_DKL-GFlowNet.bundle', '4930bf1c49dd457549ac33d3d16a87ab4659b3ad', 31727184),
    (DIRS[1]+'/campaign_12345_fourier_DKL-Random.bundle', 'c9e11fdfc7bbbcd3f7b36f21afaaa82ccd2cc143', 24215689),
    (DIRS[1]+'/campaign_12345_fourier_GA.bundle', '7b11973a7f79f7a0aa095bc67614a712f3f8e97a', 35448587),
    (DIRS[1]+'/campaign_12345_fourier_GFlowNet.bundle', 'a72a0b3f47ed80d806825163c472a952fd59af14', 32508291),
    (DIRS[1]+'/campaign_12345_fourier_Random.bundle', '18506d164f31c9d5bf66142cb39811293f1319b1', 22291868),
    (DIRS[1]+'/campaign_12345_hold_DKL-GA.bundle', 'ea0f3fb0d53015e760ef00221bfea69b789aa08a', 27877915),
    (DIRS[1]+'/campaign_12345_hold_DKL-GFlowNet.bundle', '52125a458f2f0ebd3374a4becf98a07915b93bab', 23885878),
    (DIRS[1]+'/campaign_12345_hold_DKL-Random.bundle', 'fb263e2018a9bef51dcedb6f95c87cf6daca03b3', 18609240),
    (DIRS[1]+'/campaign_12345_hold_GA.bundle', '2bf36d77d0c98d19d80b08a2aa2f4fb545cf428a', 27242274),
    (DIRS[1]+'/campaign_12345_hold_GFlowNet.bundle', '87a4ec008f5a62e98fe6308e5e2fe17a29350ef1', 25665162),
    (DIRS[1]+'/campaign_12345_hold_Random.bundle', 'e760d664425d041764c779363bb809d62a26afea', 16999654),
    (DIRS[1]+'/campaign_12345_lagrange_DKL-GA.bundle', '8b6aa01f78367b430f2dca943f32544235101aa9', 37155088),
    (DIRS[1]+'/campaign_12345_lagrange_DKL-GFlowNet.bundle', '24514d72541b0f18f1789a3a529b04f08835bff3', 27038706),
    (DIRS[1]+'/campaign_12345_lagrange_DKL-Random.bundle', '803bbf791d53a79459e3cfcd973a4b47ab0c095f', 21524429),
    (DIRS[1]+'/campaign_12345_lagrange_GA.bundle', '5ce44d9f4e082a7c5bbba9757c2599dc3caf1e1a', 30643735),
    (DIRS[1]+'/campaign_12345_lagrange_GFlowNet.bundle', 'b740db5b5dfe27f544585a45d7348a008b22a976', 26291822),
    (DIRS[1]+'/campaign_12345_lagrange_Random.bundle', '1ccd6492ddf4b68429f2599a5c472fc4e55939db', 17941587),
    (DIRS[1]+'/campaign_12345_ramp_DKL-GA.bundle', '410fada6aeebccc31a8aa867adc21ea34155d582', 40361961),
    (DIRS[1]+'/campaign_12345_ramp_DKL-GFlowNet.bundle', '2deedd2568107dc4b675a680227e3075f6990b8f', 32576736),
    (DIRS[1]+'/campaign_12345_ramp_DKL-Random.bundle', '08e6db3ddcd0e29c1ddadb3a97878a1733b17d9e', 19361325),
    (DIRS[1]+'/campaign_12345_ramp_GA.bundle', '550c1de7440f1f65f65ec7a93a7ba8e3303ea680', 35383811),
    (DIRS[1]+'/campaign_12345_ramp_GFlowNet.bundle', 'c4c64d2cdb8b3cd71ddfa703f47fa1a922884cd0', 29477066),
    (DIRS[1]+'/campaign_12345_ramp_Random.bundle', '3824b0812a8656b82ec9caa11a27d37baab2a62c', 17887732),
    (DIRS[1]+'/campaign_42_fourier_DKL-GA.bundle', 'c247a90a5d8e47d6c645c0cab9903698222bbbed', 31723394),
    (DIRS[1]+'/campaign_42_fourier_DKL-GFlowNet.bundle', '830a55778c368f5cc0bbb3859e3e54aaec558bd0', 34703719),
    (DIRS[1]+'/campaign_42_fourier_DKL-Random.bundle', 'b3422072bf95b97b414b441b1d1b2dc283a7e4ed', 25197358),
    (DIRS[1]+'/campaign_42_fourier_GA.bundle', 'bbe0b803f2dfb0a6f2f8f38c5b2b631d5b8b1b3e', 31604227),
    (DIRS[1]+'/campaign_42_fourier_GFlowNet.bundle', '33e822a2070738b125a23fc04f3fc9fbee0b93a7', 32440710),
    (DIRS[1]+'/campaign_42_fourier_Random.bundle', 'c9225672f00d3c8a8aefc4a10ebba2bf1a769859', 20995933),
    (DIRS[1]+'/campaign_42_hold_DKL-GA.bundle', 'e8fd4acd450b3a613b1e2605ad058627cc0c7025', 26596186),
    (DIRS[1]+'/campaign_42_hold_DKL-GFlowNet.bundle', '140a8befcc80a6b84ea2006ce9349149e875f4c5', 24596461),
    (DIRS[1]+'/campaign_42_hold_DKL-Random.bundle', 'd5be42cf2a3d2da7bbea08dd2d02f2374f56bc51', 17400574),
    (DIRS[1]+'/campaign_42_hold_GA.bundle', '6d78da773e5d6f87ee5f905a38699dd2c0264b8f', 27044756),
    (DIRS[1]+'/campaign_42_hold_GFlowNet.bundle', 'a67bb93912e74e049624053ba059049c2fe92a2f', 23817835),
    (DIRS[1]+'/campaign_42_hold_Random.bundle', 'eb2b24325a3c73e08948e56cfa370abdd1ffedee', 16429796),
    (DIRS[1]+'/campaign_42_lagrange_DKL-GA.bundle', '95300c3d59457470640116a61e4e10ba6dff39c0', 32761066),
    (DIRS[1]+'/campaign_42_lagrange_DKL-GFlowNet.bundle', '1b6fd5e73ac7c4bdb6f8a482c45686e1da7ad5f8', 29889161),
    (DIRS[1]+'/campaign_42_lagrange_DKL-Random.bundle', '98885eca029e19088291a9e5ac8aadb6f4bd4fb7', 21871593),
    (DIRS[1]+'/campaign_42_lagrange_GA.bundle', 'b85977f31c467ba3e0340f004d66e84bec416bc5', 27256332),
    (DIRS[1]+'/campaign_42_lagrange_GFlowNet.bundle', '86b489aff351bbc75959e69e7b37b872b12a7082', 24370297),
    (DIRS[1]+'/campaign_42_lagrange_Random.bundle', '84c8870c0be81a195d61da5f213215062db51433', 17933673),
    (DIRS[1]+'/campaign_42_ramp_DKL-GA.bundle', 'fcbcaca9c7330be70b3f47f90ae6c3d43a453e6b', 32830527),
    (DIRS[1]+'/campaign_42_ramp_DKL-GFlowNet.bundle', '1b992a8f4517f76d09562063b4342dddb33a2b9f', 30071381),
    (DIRS[1]+'/campaign_42_ramp_DKL-Random.bundle', 'fc3c96de7c11c90318154bc27a74c950e7a1bb00', 21234909),
    (DIRS[1]+'/campaign_42_ramp_GA.bundle', '7a8b9c27f484f2ef18b89f4d7b1d6b8e1d107180', 30269623),
    (DIRS[1]+'/campaign_42_ramp_GFlowNet.bundle', '3aae0d8a4394fa8d62103110a03c5a88aed8ce5b', 31125359),
    (DIRS[1]+'/campaign_42_ramp_Random.bundle', '2a1a92ee9c6e61bd343ae0ea098392658e0f3438', 19884526),
    (DIRS[1]+'/campaign_67890_fourier_DKL-GA.bundle', 'c2e3992892fe54cf3fe5585ba1b6c87c857b4821', 30536820),
    (DIRS[1]+'/campaign_67890_fourier_DKL-GFlowNet.bundle', 'f17049f9a1407d9d47ff3cd33382d445ab4aa2ef', 34566686),
    (DIRS[1]+'/campaign_67890_fourier_DKL-Random.bundle', 'a1006a1cd1918af9793f5f3f06a24f0863d7d8db', 24942652),
    (DIRS[1]+'/campaign_67890_fourier_GA.bundle', 'df0349506c0e34e4b4860435f6f81f8d00dc181b', 28071081),
    (DIRS[1]+'/campaign_67890_fourier_GFlowNet.bundle', 'e9ada70f47aae6de83d0543774c553ec824e873f', 32888429),
    (DIRS[1]+'/campaign_67890_fourier_Random.bundle', '32fe6b1293affdb5df27ff042daca2661a3ee26d', 21433651),
    (DIRS[1]+'/campaign_67890_hold_DKL-GA.bundle', '63591dce270f710cea0518d02b5120f24d411a79', 27822325),
    (DIRS[1]+'/campaign_67890_hold_DKL-GFlowNet.bundle', '1d211e0bc878468356ad0d221118f406a2093b9c', 23103215),
    (DIRS[1]+'/campaign_67890_hold_DKL-Random.bundle', 'e1e1a0095a770cb92477b26dd02edc61c92a430c', 18790979),
    (DIRS[1]+'/campaign_67890_hold_GA.bundle', 'c8642492e6dedf71e4f0d6493910e1711a1c3953', 26564947),
    (DIRS[1]+'/campaign_67890_hold_GFlowNet.bundle', '5c40f9d3ac582a4003b09c7c54f34e752dd05788', 23267396),
    (DIRS[1]+'/campaign_67890_hold_Random.bundle', '74a3c3423ce0cf6c468aa3e06c0579f283bbd595', 16656171),
    (DIRS[1]+'/campaign_67890_lagrange_DKL-GA.bundle', 'fb898b00865545237116b651bf30b65b922d544f', 30549914),
    (DIRS[1]+'/campaign_67890_lagrange_DKL-GFlowNet.bundle', '6f1f4401613bc37e5f702d05555e6690271fd7c8', 28411076),
    (DIRS[1]+'/campaign_67890_lagrange_DKL-Random.bundle', '5c6f6635b01b19ec39e2bc427eef5f3dc10b4868', 22106430),
    (DIRS[1]+'/campaign_67890_lagrange_GA.bundle', '9ab9aaa55eeae1155eaf567d440f434c1b33c992', 26853563),
    (DIRS[1]+'/campaign_67890_lagrange_GFlowNet.bundle', '37d10ae4c2f9774a307d579d5e437097805a58e5', 27950280),
    (DIRS[1]+'/campaign_67890_lagrange_Random.bundle', 'c33e4a18b7def19d303035288f1fa8b7977a4d8e', 18611058),
    (DIRS[1]+'/campaign_67890_ramp_DKL-GA.bundle', '144e54ba155cb9031d8a7fe17484cce52879b993', 31320730),
    (DIRS[1]+'/campaign_67890_ramp_DKL-GFlowNet.bundle', '13a5adc8dc7342f572a2e2c1c8bcc37748e06f18', 28617432),
    (DIRS[1]+'/campaign_67890_ramp_DKL-Random.bundle', '21a472a9767df39b4657d94fa5384dbbf9a8ef21', 20809927),
    (DIRS[1]+'/campaign_67890_ramp_GA.bundle', 'de6eb1be2e51e1a73334964d1b57e0122d2c08ce', 31399455),
    (DIRS[1]+'/campaign_67890_ramp_GFlowNet.bundle', '62deb8f42f3d063cc9868e28629d846af3749348', 32934520),
    (DIRS[1]+'/campaign_67890_ramp_Random.bundle', '3e268cead3177c313ed0782980694a4dcc95fc43', 17014749),
    (DIRS[0]+'/campaign_12345_direct_DKL-GA.bundle', '8daa39712f10e12b86e3c07c25d3072681bb6016', 34708290),
    (DIRS[0]+'/campaign_12345_direct_DKL-GFlowNet-L05.bundle', 'e623a5fd9f228e06309ed1714724c4bb6bc68f2a', 29883269),
    (DIRS[0]+'/campaign_12345_direct_DKL-GFlowNet-L10.bundle', 'b8868a5660aa46a9b24874cf3f6bab94125a7c4d', 22693267),
    (DIRS[0]+'/campaign_12345_direct_DKL-Random.bundle', '89366dabdfd60c40acd921abad4f571a35dbbbd5', 27107844),
    (DIRS[0]+'/campaign_12345_direct_GA.bundle', '0a19a10948f29cdf3aae5acffcbd0faa99aa1e86', 37325729),
    (DIRS[0]+'/campaign_12345_direct_GFlowNet-L05.bundle', 'bcd4fe238143d77c526e86cdd5e7b6eb92472dbe', 27287831),
    (DIRS[0]+'/campaign_12345_direct_GFlowNet-L10.bundle', '24e93e9604924a2a881c31950497443791466e53', 21353589),
    (DIRS[0]+'/campaign_12345_direct_Random.bundle', 'a30962008078d0aacb112322c3224b4df88041a7', 24167915),
    (DIRS[0]+'/campaign_42_direct_DKL-GA.bundle', '1819ff7da7fcbfe57fe3c37fc897196b7e16c8f3', 36977880),
    (DIRS[0]+'/campaign_42_direct_DKL-GFlowNet-L05.bundle', 'f117bb9d68e0b4799cde3f5c947c44a290dc18d0', 29175851),
    (DIRS[0]+'/campaign_42_direct_DKL-GFlowNet-L10.bundle', '416e2567a8963cc3a4d96f6426dbd4099f5aeb3a', 21178664),
    (DIRS[0]+'/campaign_42_direct_DKL-Random.bundle', '52dd35434a407d3a09196505420cc896e98e7956', 26904012),
    (DIRS[0]+'/campaign_42_direct_GA.bundle', '51b43a46f9203ac3514b29bd945fc89eb3d9c505', 38494949),
    (DIRS[0]+'/campaign_42_direct_GFlowNet-L05.bundle', 'd18da36b4ae6e739ce472b77b92aa602a23d154f', 27198974),
    (DIRS[0]+'/campaign_42_direct_GFlowNet-L10.bundle', 'cac450acad4fe25308a0f6818ba4856d8c04dc88', 21843632),
    (DIRS[0]+'/campaign_42_direct_Random.bundle', '5881e1d9e6ea0686373568597b1c2799b737223c', 25378281),
    (DIRS[0]+'/campaign_67890_direct_DKL-GA.bundle', 'b00ef2054f3f5e4464686387b8e985c200ad59e3', 38531720),
    (DIRS[0]+'/campaign_67890_direct_DKL-GFlowNet-L05.bundle', 'fd2c5e84744da788f8c54cabef0b7dc4fef00f10', 29426508),
    (DIRS[0]+'/campaign_67890_direct_DKL-GFlowNet-L10.bundle', '86385d53e3b75f01e8235113480ad91e3711670b', 21836161),
    (DIRS[0]+'/campaign_67890_direct_DKL-Random.bundle', '8effbf71d1588c355c150bcbfd499dbb681ee5af', 27730779),
    (DIRS[0]+'/campaign_67890_direct_GA.bundle', '4c648796be779d20493a629d5c952e1b94f30bb5', 40154572),
    (DIRS[0]+'/campaign_67890_direct_GFlowNet-L05.bundle', 'c5653ea61ed9f1f78390a6f0c2c3ef799a5c8c94', 25956774),
    (DIRS[0]+'/campaign_67890_direct_GFlowNet-L10.bundle', '83c55216a2f4311d4e3f9bb208722682a3635a6c', 21890052),
    (DIRS[0]+'/campaign_67890_direct_Random.bundle', 'd2ce20be28ef7fb9127f16d9ef3bd48465270881', 27198891),
]

_BASE = "https://raw.githubusercontent.com/SergeiVKalinin/PYBAMM_Optimization/"
_FILES = ("waveforms.npz", "groups.csv")
_DIGEST = {
    "T": "a73d06bd25e11b6a2cf26e07059b52a1e63c5f61b3390843afcbe5c3f0b4135c",
    "D": "fc9489c2f645583f01dbc2b43f81bde3c4a3c683df2394efc5b5799ace0c95cb",
    "seed": "95a7f5514d4be2e9da5aac4ee70cc26aed0e7c0650f959105468784a596310f9",
    "VI": "7632698fed5547495af6fabb44ea5dafc3e0af5abb024c99180f58ebd2cc9199",
    "groups": "c788edf4c16f4ff5c88ee6e1fae91b4e0a12e25de88f7b0aa923924a931af8cf",
}


def _validate(folder):
    """Check ordered IDs, labels, duration, seeds, waveform data and group membership."""
    def check(key, data):
        if hashlib.sha256(data).hexdigest() != _DIGEST[key]:
            raise ValueError(f"{key} differs from the 3B cohort. Check {folder} before rerunning.")

    with np.load(folder / "waveforms.npz", allow_pickle=False) as file:
        ids = file["ID"]
        if len(ids) != 13384 or hashlib.sha256("\n".join(ids).encode()).hexdigest() != COHORT_HASH:
            raise ValueError("Cohort ID or order differs from the original 13,384 histories")
        vi = file["VI"]
        if vi.shape != (13384, 512, 2):
            raise ValueError("Expected two channels and 512 bins per trajectory")
        check("VI", vi.astype("<f4", copy=False).tobytes())
        check("seed", file["seed"].astype("<i8", copy=False).tobytes())
        for key in ("D", "T"):
            # Allow the tiny CSV round-trip difference in the original Type C ZIP.
            check(key, file[key].astype("<f8", copy=False).round(7).tobytes())
    check("groups", (folder / "groups.csv").read_bytes().replace(b"\r\n", b"\n"))


def _bundle(record, directory):
    relative, oid, size = record
    path = directory / Path(relative).name

    def matches(p):
        if not p.is_file() or p.stat().st_size != size:
            return False
        digest = hashlib.sha1(f"blob {size}\0".encode())
        with p.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest() == oid

    if matches(path):
        return path
    url = _BASE + SOURCE_COMMIT + "/" + quote(relative)
    tmp = path.with_suffix(".part")
    for attempt in range(4):
        try:
            with urlopen(url, timeout=180) as stream, tmp.open("wb") as fp:
                shutil.copyfileobj(stream, fp, 1 << 20)
            if not matches(tmp):
                raise ValueError(f"Git blob mismatch for {relative}")
            tmp.replace(path)
            return path
        except Exception:
            tmp.unlink(missing_ok=True)
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def _bin_means(t, vi):
    """Exactly integrate piecewise-linear samples over 512 equal physical-time bins."""
    edges = np.linspace(0, t[-1], 513)
    area = 0.5 * (vi[:, :-1] + vi[:, 1:]) * np.diff(t)
    cum = np.column_stack((np.zeros(2), area.cumsum(1)))
    i = t.searchsorted(edges, side="right") - 1
    edge_value = np.stack([np.interp(edges, t, ch) for ch in vi])
    integral = cum[:, i] + 0.5 * (vi[:, i] + edge_value) * (edges - t[i])
    return (np.diff(integral, axis=1) / (t[-1] / 512)).T.astype("float32")


def _rebuild(dest, directory):
    directory.mkdir(exist_ok=True, parents=True)
    manifest = sorted(SOURCES, key=lambda row: Path(row[0]).stem)
    seen, group, traces, times, labels, runs = set(), [], [], [], [], []
    print(f"Verifying {len(manifest)} bundles, downloading missing files ({sum(r[2] for r in manifest)/1e9:.2f} GB if uncached).")
    with ThreadPoolExecutor(max_workers=4) as pool:
        for count, p in enumerate(pool.map(lambda r: _bundle(r, directory), manifest), 1):
            with zipfile.ZipFile(p) as z:
                for line in z.read("evaluations.jsonl").splitlines():
                    row = json.loads(line)
                    if not row.get("trace_path") or not row["target_reached"] or row["generation"] == 0:
                        continue
                    with np.load(io.BytesIO(z.read(row["trace_path"])), allow_pickle=False) as f:
                        t = f["t_s"]
                        t = t - t[0]
                        vi = np.stack([f["V_V"], -f["I_A"]])  # positive on charge
                    key = hashlib.sha256(np.vstack([t, vi]).round(6).tobytes()).digest()
                    if key in seen:
                        continue
                    seen.add(key)
                    traces.append(_bin_means(t, vi))
                    times.append(t[-1])
                    labels.append(row["gross_mAh"])
                    runs.append(row["seed"])
                    family = "direct" if "direct" in p.stem else row["grammar"]
                    group.append([row["candidate_id"], family, row["within_diagnostic_window"]])
            if count % 12 == 0:
                print(f"{count}/{len(manifest)} bundles processed", flush=True)
    ids = np.asarray([r[0] for r in group], dtype=str)
    pd.DataFrame(group, columns=["candidate_id", "grammar", "within_diagnostic_window"]).to_csv(
        dest / "groups.csv", index=False, lineterminator="\n")
    np.savez_compressed(dest / "waveforms.npz", VI=traces, T=times, D=labels, ID=ids, seed=runs)


def ensure_inputs(folder="inputs", archive=None, directory="public_bundles"):
    """Use validated local inputs, the optional Type C ZIP, or the pinned GitHub bundles."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if all((folder / name).is_file() for name in _FILES):
        _validate(folder)
        return folder
    if archive is None and Path("Type_C_Analysis.zip").is_file():
        archive = "Type_C_Analysis.zip"
    with TemporaryDirectory(dir=folder) as tmp:
        staging = Path(tmp)
        if archive is not None:
            with zipfile.ZipFile(archive) as z:
                for name in _FILES:
                    member = z.getinfo("inputs/" + name)
                    if member.file_size > 80_000_000:
                        raise ValueError(f"Unexpected size for {member.filename}")
                    with z.open(member) as src, (staging / name).open("wb") as dst:
                        shutil.copyfileobj(src, dst)
        else:
            _rebuild(staging, Path(directory))
        _validate(staging)
        for name in _FILES:
            (staging / name).replace(folder / name)
    return folder
