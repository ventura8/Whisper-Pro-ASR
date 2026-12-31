"use strict";

// htmlhint 1.9.2 calls globStream, which glob 15 removed. Every glob before 15.0.5 has a published
// advisory (GHSA-ph72-6qx5-m2gq), so the patched release is used and only that function is added.
const { Readable } = require("node:stream");
const patched = require("glob-patched");

const globStream = (pattern, options) => Readable.from(patched.globIterate(pattern, options));

module.exports = { ...patched, globStream };
