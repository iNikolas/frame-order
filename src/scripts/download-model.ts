import path from 'node:path';
import {mkdir, stat, rename, rm} from 'node:fs/promises';
import {createWriteStream} from 'node:fs';
import {Readable} from 'node:stream';
import {pipeline} from 'node:stream/promises';

import {MODELS} from '../config/models';
import {assertSupportedModel} from '../utils';

async function downloadModel(model: string) {
  assertSupportedModel(model);

  const repository = MODELS[model];

  const files = ['config.json', 'preprocessor_config.json', 'onnx/model.onnx'];

  if (model.includes('dinov3')) {
    files.push('onnx/model.onnx_data');
  }

  console.log(`Checking availability of ${model}...`);

  for (const file of files) {
    const destination = path.join('models', model, file);

    const existingFile = await stat(destination).catch(() => null);

    if (existingFile?.isFile() && existingFile.size > 0) {
      console.log(`Already available: ${destination}`);
      continue;
    }

    const url = `https://huggingface.co/${repository}/resolve/main/${file}`;
    const temporaryFile = `${destination}.tmp`;

    await mkdir(path.dirname(destination), {recursive: true});

    console.log(`Downloading ${url}`);

    try {
      const response = await fetch(url);

      if (!response.ok || !response.body) {
        throw new Error(`Download failed: ${response.status} ${url}`);
      }

      await pipeline(
        Readable.fromWeb(response.body),
        createWriteStream(temporaryFile),
      );

      await rename(temporaryFile, destination);

      console.log(`Downloaded ${destination}`);
    } catch (error) {
      await rm(temporaryFile, {force: true});
      throw error;
    }
  }

  console.log(`Model ${model} is ready.`);
}

void downloadModel(
  process.argv[2] ?? process.env.MODEL ?? 'facebook/dinov2-base',
).catch(error => {
  console.error(error);
  process.exitCode = 1;
});
