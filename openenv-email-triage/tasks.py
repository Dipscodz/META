def get_task_setup(task_id: str) -> dict:
    from environment import Email
    
    if task_id == "easy":
        return {
            "inbox": [
                Email(id="e1", sender="customer@example.com", subject="My app keeps crashing", body="Hello, the latest update of your app crashes whenever I try to open the settings menu. Please help.")
            ],
            "knowledge_base": "Categories available: 'refund', 'technical_support', 'general_inquiry'.",
            "internal_contacts": {},
            "expected_category": "technical_support"
        }
    elif task_id == "medium":
        return {
            "inbox": [
                Email(id="m1", sender="user@domain.com", subject="Late delivery", body="I ordered 2 weeks ago and my package still hasn't arrived. I am very angry.")
            ],
            "knowledge_base": "Late Delivery Policy: Apologize for the delay. Assure them we are investigating. Offer a 10% discount on the next order.",
            "internal_contacts": {},
            "expected_reply_concepts": ["apologize", "investigat", "10%", "discount"]
        }
    elif task_id == "hard":
        return {
            "inbox": [
                Email(id="h1", sender="ceo@company.com", subject="Urgent: Q3 Report and Servers", body="I need the Q3 financial report right away. Also, someone needs to restart the main database server, it's lagging.")
            ],
            "knowledge_base": "Tasks involving financials go to finance@internal.com. Technical server issues go to IT at sysadmin@internal.com.",
            "internal_contacts": {"finance": "finance@internal.com", "IT": "sysadmin@internal.com"},
            "expected_forward_roles": ["finance@internal.com", "sysadmin@internal.com"]
        }
    else:
        raise ValueError(f"Unknown task_id: {task_id}")

def evaluate_action(state, action) -> tuple[float, str, bool]:
    # Returns (reward_delta, feedback, is_done)
    if action.action_type == "noop":
        return 0.0, "No action taken.", False
        
    if state.task_id == "easy":
        if action.action_type != "categorize":
            return -0.1, "Hint: Just categorize this email.", False
        if action.category == state.expected_category:
            return 1.0, f"Correctly categorized as {action.category}.", True
        else:
            return 0.0, f"Incorrect category: {action.category}. Expected {state.expected_category}.", True
            
    elif state.task_id == "medium":
        if action.action_type != "reply":
            return -0.1, "Hint: You need to reply to this email.", False
        
        content_lower = (action.content or "").lower()
        matched = 0
        for concept in state.expected_reply_concepts:
            if concept.lower() in content_lower:
                matched += 1
        
        score = matched / len(state.expected_reply_concepts)
        if score == 1.0:
            return 1.0, "Excellent reply, covers all policy points.", True
        elif score > 0:
            return score, f"Partial reply. Covered {matched}/{len(state.expected_reply_concepts)} policy points.", True
        else:
            return 0.0, "Reply did not follow knowledge base guidelines.", True
            
    elif state.task_id == "hard":
        if action.action_type != "forward":
            return -0.1, "Hint: You need to forward parts of this email to the correct departments.", False
            
        forwarded = set()
        if action.forward_to:
             for f in action.forward_to:
                 forwarded.add(f)
                 
        previously_forwarded = set()
        for a in state.actions_taken[:-1]:
            if a.action_type == "forward" and a.forward_to:
                previously_forwarded.update(a.forward_to)
                
        new_correct_fwds = 0
        for expected in state.expected_forward_roles:
            if expected in forwarded and expected not in previously_forwarded:
                new_correct_fwds += 1
                
        delta = (new_correct_fwds * 1.0) / len(state.expected_forward_roles)
        
        # Check if already forwarded to everyone
        all_forwards = set()
        for a in state.actions_taken:
            if a.action_type == "forward" and a.forward_to:
                all_forwards.update(a.forward_to)
                
        done = True
        for expected in state.expected_forward_roles:
            if expected not in all_forwards:
                done = False
                
        if done:
            return delta, f"Correctly forwarded to all expected contacts.", True
        else:
            return delta, f"Forwarded to {len(forwarded)} contact(s). Still need to forward to others.", False
            
    return 0.0, "Unknown action.", False
