// Artillery Load Test Helper Functions

// Generate unique client IDs for different tiers
function setClientId(req, context, ee, next) {
  const clientTiers = ['free', 'basic', 'premium', 'enterprise'];
  const randomTier = clientTiers[Math.floor(Math.random() * clientTiers.length)];
  const clientId = `${randomTier}_client_${Math.floor(Math.random() * 1000)}`;
  
  req.headers['X-Client-ID'] = clientId;
  context.vars.client_id = clientId;
  
  return next();
}

// Custom response validation
function validateResponse(req, res, context, ee, next) {
  if (res.statusCode >= 400) {
    console.log(`Error ${res.statusCode}: ${res.body}`);
  }
  
  // Track rate limiting
  if (res.statusCode === 429) {
    ee.emit('counter', 'rate_limited', 1);
    console.log(`Rate limited for client: ${context.vars.client_id}`);
  }
  
  return next();
}

// Log successful task submissions
function logTaskSubmission(req, res, context, ee, next) {
  if (res.statusCode === 200 && res.body) {
    try {
      const body = JSON.parse(res.body);
      if (body.task_id) {
        console.log(`Task submitted: ${body.task_id} for client: ${context.vars.client_id}`);
        ee.emit('counter', 'tasks_submitted', 1);
      }
    } catch (e) {
      // Ignore JSON parse errors
    }
  }
  
  return next();
}

module.exports = {
  setClientId,
  validateResponse,
  logTaskSubmission
};
