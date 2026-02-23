"""
HealthAI - Email Module
Sends PDF reports to patients via SMTP.
Configure via environment variables.
"""

import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders
from datetime import datetime


def get_smtp_config():
    """Get SMTP config from environment variables."""
    return {
        "host": os.environ.get("SMTP_HOST", "smtp.gmail.com"),
        "port": int(os.environ.get("SMTP_PORT", "587")),
        "user": os.environ.get("SMTP_USER", ""),
        "password": os.environ.get("SMTP_PASSWORD", ""),
        "from_name": os.environ.get("SMTP_FROM_NAME", "HealthAI System"),
        "from_email": os.environ.get("SMTP_FROM_EMAIL", ""),
    }


def send_report_email(
    to_email: str,
    patient_name: str,
    report_id: str,
    top_disease: str,
    severity: str,
    pdf_path: str
) -> dict:
    """
    Send medical report email with PDF attachment.
    
    Returns:
        {"success": bool, "message": str}
    """
    config = get_smtp_config()
    
    if not config["user"] or not config["password"]:
        return {
            "success": False,
            "message": "SMTP not configured. Set SMTP_USER and SMTP_PASSWORD env vars."
        }
    
    try:
        msg = MIMEMultipart('alternative')
        msg['Subject'] = f"HealthAI Medical Report - {report_id}"
        msg['From'] = f"{config['from_name']} <{config['from_email'] or config['user']}>"
        msg['To'] = to_email
        
        severity_colors = {
            "Low": "#16a34a",
            "Medium": "#d97706",
            "High": "#dc2626"
        }
        sev_color = severity_colors.get(severity, "#d97706")
        
        html_body = f"""
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
</head>
<body style="margin:0;padding:0;background:#f3f4f6;font-family:'Segoe UI',Arial,sans-serif;">
  <div style="max-width:600px;margin:30px auto;background:#fff;border-radius:12px;overflow:hidden;box-shadow:0 4px 20px rgba(0,0,0,0.1);">
    
    <!-- Header -->
    <div style="background:#1a3a5c;padding:30px;text-align:center;">
      <h1 style="color:#fff;margin:0;font-size:28px;letter-spacing:1px;">HealthAI</h1>
      <p style="color:#93c5fd;margin:5px 0 0;font-size:13px;">AI-Assisted Disease Prediction System</p>
    </div>
    
    <!-- Content -->
    <div style="padding:30px;">
      <p style="color:#374151;font-size:16px;">Dear <strong>{patient_name}</strong>,</p>
      
      <p style="color:#6b7280;font-size:14px;line-height:1.6;">
        Your HealthAI medical assessment report is ready. Please find your personalized health report attached as a PDF document.
      </p>
      
      <!-- Report Summary Card -->
      <div style="background:#f0f9ff;border-left:4px solid #2563eb;border-radius:8px;padding:20px;margin:24px 0;">
        <h3 style="color:#1a3a5c;margin:0 0 15px;font-size:14px;text-transform:uppercase;letter-spacing:1px;">Report Summary</h3>
        <table width="100%" style="font-size:13px;">
          <tr>
            <td style="color:#6b7280;padding:4px 0;">Report ID</td>
            <td style="color:#1f2937;font-weight:bold;text-align:right;">{report_id}</td>
          </tr>
          <tr>
            <td style="color:#6b7280;padding:4px 0;">Primary Prediction</td>
            <td style="color:#2563eb;font-weight:bold;text-align:right;">{top_disease}</td>
          </tr>
          <tr>
            <td style="color:#6b7280;padding:4px 0;">Severity Level</td>
            <td style="color:{sev_color};font-weight:bold;text-align:right;">{severity}</td>
          </tr>
          <tr>
            <td style="color:#6b7280;padding:4px 0;">Generated On</td>
            <td style="color:#1f2937;text-align:right;">{datetime.now().strftime('%d %b %Y, %H:%M')}</td>
          </tr>
        </table>
      </div>
      
      <!-- Disclaimer -->
      <div style="background:#fef3c7;border:1px solid #fbbf24;border-radius:8px;padding:16px;margin:20px 0;">
        <p style="color:#92400e;font-size:12px;margin:0;line-height:1.6;">
          ⚠️ <strong>Medical Disclaimer:</strong> This AI-generated report is a decision-support tool only.
          It does <strong>NOT</strong> replace professional medical diagnosis or advice. 
          Please consult a qualified healthcare professional before making any medical decisions.
        </p>
      </div>
      
      <p style="color:#6b7280;font-size:13px;line-height:1.6;">
        If you have any questions about your report, please consult your healthcare provider.
        For emergencies, please contact emergency services immediately.
      </p>
    </div>
    
    <!-- Footer -->
    <div style="background:#f9fafb;border-top:1px solid #e5e7eb;padding:20px;text-align:center;">
      <p style="color:#9ca3af;font-size:11px;margin:0;">
        This is an automated message from HealthAI. Please do not reply to this email.<br/>
        HealthAI | AI-Powered Healthcare Decision Support
      </p>
    </div>
  </div>
</body>
</html>"""
        
        msg.attach(MIMEText(html_body, 'html'))
        
        # Attach PDF
        if pdf_path and os.path.exists(pdf_path):
            with open(pdf_path, 'rb') as f:
                attachment = MIMEBase('application', 'octet-stream')
                attachment.set_payload(f.read())
                encoders.encode_base64(attachment)
                attachment.add_header(
                    'Content-Disposition',
                    f'attachment; filename="HealthAI_Report_{report_id}.pdf"'
                )
                msg.attach(attachment)
        
        # Send email
        with smtplib.SMTP(config["host"], config["port"]) as server:
            server.ehlo()
            server.starttls()
            server.login(config["user"], config["password"])
            server.send_message(msg)
        
        return {"success": True, "message": f"Report emailed to {to_email}"}
    
    except smtplib.SMTPAuthenticationError:
        return {"success": False, "message": "SMTP authentication failed. Check credentials."}
    except Exception as e:
        return {"success": False, "message": f"Email send failed: {str(e)}"}
