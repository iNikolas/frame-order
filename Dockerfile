FROM node:26-slim AS base

FROM base AS builder
WORKDIR /app

COPY package*.json tsconfig.json ./
RUN npm ci

COPY src ./src
RUN npm run build

FROM base AS runner
WORKDIR /app

COPY package*.json ./
RUN npm ci --omit=dev

ARG MODEL=facebook/dinov2-base
ARG SUPPORTED_FORMATS="jpg, jpeg, png, webp, tif, tiff, bmp"
ARG BENCHMARK=false

COPY --from=builder /app/build ./build

RUN node build/src/scripts/download-model.js "${MODEL}"

RUN printf "MODEL=%s\nSUPPORTED_FORMATS=%s\nBENCHMARK=%s\n" "$MODEL" "$SUPPORTED_FORMATS" "$BENCHMARK" > .env

CMD ["node", "--env-file=.env", "build/src/index.js"]