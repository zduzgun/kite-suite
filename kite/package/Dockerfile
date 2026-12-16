# kite-judge imajı (docs/DESIGN_D_PACKAGE.md 1; Plan 6 Görev 8; sürüm KJ_VERSION, Plan 7 Görev 3).
# Derleme: package/tools/build_context.py ile hazırlanan bağlamda
#   bash package/tools/build_image.sh <sürüm>   (docker build --build-arg KJ_VERSION=<sürüm> -t kite-judge:<sürüm> .)
# BASE_IMAGE resmi python:3.13.15-slim-bookworm imajının digest ile sabitlenmiş adıdır (package/base_image.txt).
# Bütün paketler hazır tekerlekten; tek istisna pdbfixer 1.12.0 (PyPI'de tekerleği yok, saf Python): WSL ortamındaki gibi kaynak
# dağıtımından setuptools 84.0.0 ile derlenir (WSL dist-info WHEEL: Generator setuptools 84.0.0).
# Yorumlayıcı WSL ortamlarıyla aynı uv yönetimli CPython 3.13.15 (bağlamdaki python/; ağdan indirilmez).
# kite_core (Plan 8, Rust KITE çekirdeği): package/tools/build_kite_core.sh ile rust:1.98.1-slim-bookworm'da derlenmiş tekerlek
# (wheels/, SHA256 package/envs/kite_core.lock); ağsız kurulur.
ARG KJ_VERSION=0.0.0
ARG BASE_IMAGE=python:3.13.15-slim-bookworm@sha256:2325bb286ec344af3e5898cc224b5844e2707ac6e26b1632516fd3edc84a5e26
FROM ${BASE_IMAGE} AS build
ENV UV_NO_CACHE=1 UV_PYTHON_DOWNLOADS=never PIP_NO_CACHE_DIR=1
RUN pip install uv==0.12.22
COPY python/ /opt/python/
COPY repo/package/envs/ /tmp/envs/
COPY wheels/ /tmp/wheels/
RUN uv venv --python /opt/python/bin/python3.13 /opt/envs/kite \
 && uv pip install --python /opt/envs/kite/bin/python --no-deps --only-binary=:all: -r /tmp/envs/kite.lock \
 && uv pip install --python /opt/envs/kite/bin/python --no-deps /tmp/wheels/kite_core-*.whl \
 && uv pip check --python /opt/envs/kite/bin/python \
 && uv venv --python /opt/python/bin/python3.13 /opt/envs/prep \
 && grep -v '^pdbfixer==' /tmp/envs/prep.lock > /tmp/prep_wheels.lock \
 && uv pip install --python /opt/envs/prep/bin/python --no-deps --only-binary=:all: -r /tmp/prep_wheels.lock \
 && echo "setuptools==84.0.0" > /tmp/build_constraints.txt \
 && uv pip install --python /opt/envs/prep/bin/python --no-deps --build-constraints /tmp/build_constraints.txt "$(grep '^pdbfixer==' /tmp/envs/prep.lock)"
# prep ortamında `uv pip check` yok: pdbfixer 1.12.0 Python 3.13 için legacy-cgi bildiriyor, WSL başvuru ortamında da kurulu değil
# (hazırlık o ortamda çalıştı). Ortam kilitle birebir aynı tutulur; R0 (selftest) dondurmayı kilitle karşılaştırır.

FROM ${BASE_IMAGE}
ARG KJ_VERSION
LABEL org.opencontainers.image.title="kite-judge" org.opencontainers.image.version="${KJ_VERSION}" org.opencontainers.image.licenses="Apache-2.0"
COPY --from=build /opt/python/ /opt/python/
COPY --from=build /opt/envs/ /opt/envs/
COPY repo/ /opt/kite/repo/
COPY blobs/ /opt/kite/blobs/
COPY bin/ /opt/kite/bin/
COPY runtime.container.json /opt/kite/runtime.json
# libgomp1: LightGBM'in OpenMP sistem kitaplığı (kullanıcı onayı 09.10.2026; Debian bookworm, sürüm sabit)
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1=12.2.0-14+deb12u1 \
 && rm -rf /var/lib/apt/lists/*
RUN chmod 755 /opt/kite/bin/* /opt/kite/blobs/vina /opt/kite/blobs/mmseqs \
 && cp /opt/kite/repo/package/LICENSE /opt/kite/repo/package/NOTICE /opt/kite/repo/package/THIRD_PARTY_LICENSES /opt/kite/ \
 && useradd -m -u 1000 kite \
 && mkdir -p /home/kite/.cache/kite-judge && chown -R kite:kite /home/kite/.cache
USER kite
ENV KITE_JUDGE_RUNTIME=/opt/kite/runtime.json PYTHONPATH=/opt/kite/repo/package
WORKDIR /work
ENTRYPOINT ["/opt/kite/bin/kite-judge"]
