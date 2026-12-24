import assert from 'node:assert/strict';
import test from 'node:test';
import { suggestedGenerator, withGenerator } from '../app/lib/ready-made.ts';
import { describeField } from '../app/lib/describe-field.ts';

const groups = [
  { group: 'us_address', label: 'US address', description: '', fields: [
    { name: 'us_address.city', field: 'city', type: 'text', description: 'City', hints: ['city', 'town'] },
    { name: 'us_address.latitude', field: 'latitude', type: 'float', description: 'Latitude', hints: ['lat'] },
  ] },
];

test('field names suggest a ready-made generator', () => {
  assert.equal(suggestedGenerator(groups, 'City'), 'us_address.city');
  assert.equal(suggestedGenerator(groups, 'claim_status'), undefined);
});

test('choosing a generator keeps the rest of the field and clearing it gives the plain type back', () => {
  const chosen = withGenerator({ type: 'text', description: 'Where they live', constraints: { unique: false } }, 'us_address.city', 'text');
  assert.deepEqual(chosen, { type: 'text', description: 'Where they live', constraints: { unique: false }, generator: 'us_address.city' });
  assert.deepEqual(withGenerator('text', 'us_address.latitude', 'float'), { type: 'float', generator: 'us_address.latitude' });
  assert.equal(withGenerator({ type: 'text', generator: 'us_address.city' }, undefined), 'text');
  assert.equal(describeField({ type: 'text', generator: 'us_address.city' }), 'text · ready-made us_address.city');
});
