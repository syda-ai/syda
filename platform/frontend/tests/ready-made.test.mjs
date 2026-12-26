import assert from 'node:assert/strict';
import test from 'node:test';
import { suggestedGenerator, withGenerator } from '../app/lib/ready-made.ts';
import { describeField } from '../app/lib/describe-field.ts';

const groups = [
  { group: 'us_address', label: 'US address', description: '', fields: [
    { name: 'us_address.city', field: 'city', type: 'text', description: 'City', hints: ['city', 'town'] },
    { name: 'us_address.latitude', field: 'latitude', type: 'float', description: 'Latitude', hints: ['lat'] },
    { name: 'us_address.zip', field: 'zip', type: 'text', description: 'ZIP code', hints: ['zip_code'] },
  ] },
  { group: 'address', label: 'Address (any country)', description: '', fields: [
    { name: 'address.country', field: 'country', type: 'text', description: 'Country', hints: ['country'] },
    { name: 'address.city', field: 'city', type: 'text', description: 'City', hints: [] },
    { name: 'address.postcode', field: 'postcode', type: 'text', description: 'Postcode', hints: [] },
  ] },
];

test('field names suggest a ready-made generator', () => {
  assert.equal(suggestedGenerator(groups, 'City'), 'us_address.city');
  assert.equal(suggestedGenerator(groups, 'claim_status'), undefined);
});

test('in a table with a country column, place fields suggest the any-country address', () => {
  const table = { country: 'text', city: 'text', zip_code: 'text' };
  assert.equal(suggestedGenerator(groups, 'city', table), 'address.city');
  assert.equal(suggestedGenerator(groups, 'zip_code', table), 'address.postcode');
  assert.equal(suggestedGenerator(groups, 'country', table), 'address.country');
  assert.equal(suggestedGenerator(groups, 'zip_code', { zip_code: 'text' }), 'us_address.zip');
  assert.equal(suggestedGenerator(groups, 'lat', table), 'us_address.latitude');
});

test('choosing a generator keeps the rest of the field and clearing it gives the plain type back', () => {
  const chosen = withGenerator({ type: 'text', description: 'Where they live', constraints: { unique: false } }, 'us_address.city', 'text');
  assert.deepEqual(chosen, { type: 'text', description: 'Where they live', constraints: { unique: false }, generator: 'us_address.city' });
  assert.deepEqual(withGenerator('text', 'us_address.latitude', 'float'), { type: 'float', generator: 'us_address.latitude' });
  assert.equal(withGenerator({ type: 'text', generator: 'us_address.city' }, undefined), 'text');
  assert.equal(describeField({ type: 'text', generator: 'us_address.city' }), 'text · ready-made us_address.city');
});
